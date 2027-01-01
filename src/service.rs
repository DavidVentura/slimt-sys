use std::collections::{BTreeMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use crate::decode::{Hypothesis, Mode};
use crate::layers::Scratch;
use crate::model::{Model, ModelId, Segment};
use crate::spm::TokenId;

const MAX_BATCH_TOKENS: usize = 1024;

/// A panic while holding one of these locks can't leave its data half-updated,
/// so a poisoned lock is still good.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    model: ModelId,
    context: Arc<Vec<Vec<TokenId>>>,
    index: usize,
}

type CacheEntry = (CacheKey, Arc<Hypothesis>);

/// Direct-mapped cache of robust translations.
struct Cache(Mutex<Vec<Option<CacheEntry>>>);

impl Cache {
    fn key(model: &Model, segment: &Segment) -> Option<CacheKey> {
        (*segment.mode == Mode::Robust).then(|| CacheKey {
            model: model.id(),
            context: segment.context.clone(),
            index: segment.index,
        })
    }

    fn slot(key: &CacheKey, slots: usize) -> Option<usize> {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        (hasher.finish() as usize).checked_rem(slots)
    }

    fn get(&self, key: &CacheKey) -> Option<Arc<Hypothesis>> {
        let slots = lock(&self.0);
        let (cached, hypothesis) = slots[Self::slot(key, slots.len())?].as_ref()?;
        (cached == key).then(|| hypothesis.clone())
    }

    fn store(&self, key: CacheKey, hypothesis: Arc<Hypothesis>) {
        let mut slots = lock(&self.0);
        if let Some(slot) = Self::slot(&key, slots.len()) {
            slots[slot] = Some((key, hypothesis));
        }
    }
}

/// Identifies a segment within the call that submitted it.
#[derive(Clone, Copy)]
struct Ticket {
    request: usize,
    segment: usize,
}

struct Job {
    segment: Segment,
    ticket: Ticket,
    call: CallId,
    reply: Sender<Result<Finished, WorkerPanic>>,
}

struct Finished {
    ticket: Ticket,
    hypothesis: Arc<Hypothesis>,
}

#[derive(Debug, Clone)]
pub struct WorkerPanic(String);

#[derive(Debug)]
pub enum TranslateError {
    Cancelled,
    Panicked(WorkerPanic),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CallId(u64);

struct ModelQueue {
    model: Arc<Model>,
    /// Ordered by length so that a batch's sentences finish together, then by
    /// arrival.
    jobs: BTreeMap<(usize, u64), Job>,
}

#[derive(Default)]
struct Queue {
    models: VecDeque<ModelQueue>,
    next_sequence: u64,
    next_call: u64,
    shutdown: bool,
}

impl Queue {
    fn push(&mut self, model: &Arc<Model>, jobs: Vec<Job>) {
        if jobs.is_empty() {
            return;
        }
        let position = self.models.iter().position(|q| q.model.id() == model.id());
        let position = position.unwrap_or_else(|| {
            self.models.push_back(ModelQueue {
                model: model.clone(),
                jobs: BTreeMap::new(),
            });
            self.models.len() - 1
        });
        for job in jobs {
            let key = (job.segment.tokens().len(), self.next_sequence);
            self.next_sequence += 1;
            self.models[position].jobs.insert(key, job);
        }
    }

    /// Takes the shortest sentences of the model whose turn it is.
    fn next_batch(&mut self) -> Option<(Arc<Model>, Vec<Job>)> {
        let mut queue = self.models.pop_front()?;
        let mut batch = Vec::new();
        let mut tokens = 0;
        while let Some(entry) = queue.jobs.first_entry() {
            tokens += entry.key().0;
            if tokens > MAX_BATCH_TOKENS && !batch.is_empty() {
                break;
            }
            batch.push(entry.remove());
        }
        let model = queue.model.clone();
        if !queue.jobs.is_empty() {
            self.models.push_back(queue);
        }
        Some((model, batch))
    }

    fn withdraw(&mut self, call: CallId) {
        for queue in &mut self.models {
            queue.jobs.retain(|_, job| job.call != call);
        }
        self.models.retain(|queue| !queue.jobs.is_empty());
    }
}

struct Shared {
    queue: Mutex<Queue>,
    work: Condvar,
}

impl Shared {
    fn wait_for_batch(&self) -> Option<(Arc<Model>, Vec<Job>)> {
        let mut queue = lock(&self.queue);
        loop {
            if queue.shutdown {
                return None;
            }
            if let Some(batch) = queue.next_batch() {
                return Some(batch);
            }
            queue = self
                .work
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn run_worker(&self) {
        let mut scratch = Scratch::new();
        while let Some((model, batch)) = self.wait_for_batch() {
            let segments: Vec<&Segment> = batch.iter().map(|job| &job.segment).collect();
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                model.translate(&segments, &mut scratch)
            }));
            // A caller may drop its model as soon as it has its results, and
            // expects that to release the memory.
            drop(model);
            // A failed send means that the caller has given up on this call.
            match outcome {
                Ok(hypotheses) => {
                    for (job, hypothesis) in batch.into_iter().zip(hypotheses) {
                        let _ = job.reply.send(Ok(Finished {
                            ticket: job.ticket,
                            hypothesis: Arc::new(hypothesis),
                        }));
                    }
                }
                Err(panic) => {
                    scratch = Scratch::new();
                    let message = panic
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| panic.downcast_ref::<&str>().map(ToString::to_string))
                        .unwrap_or_else(|| "worker panicked".to_string());
                    for job in batch {
                        let _ = job.reply.send(Err(WorkerPanic(message.clone())));
                    }
                }
            }
        }
    }
}

pub struct Service {
    shared: Arc<Shared>,
    cache: Cache,
    workers: Vec<JoinHandle<()>>,
}

impl Service {
    pub fn new(workers: usize, cache_size: usize) -> Self {
        let shared = Arc::new(Shared {
            queue: Mutex::default(),
            work: Condvar::new(),
        });
        Self {
            workers: (0..workers.max(1))
                .map(|_| {
                    let shared = shared.clone();
                    std::thread::spawn(move || shared.run_worker())
                })
                .collect(),
            shared,
            cache: Cache(Mutex::new(vec![None; cache_size])),
        }
    }

    pub fn call<'s>(&'s self, cancel: &'s AtomicBool) -> Call<'s> {
        let id = {
            let mut queue = lock(&self.shared.queue);
            queue.next_call += 1;
            CallId(queue.next_call)
        };
        let (reply, results) = mpsc::channel();
        Call {
            service: self,
            cancel,
            id,
            reply,
            results,
            requests: Vec::new(),
            ready: VecDeque::new(),
            outstanding: 0,
        }
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        lock(&self.shared.queue).shutdown = true;
        self.shared.work.notify_all();
        for worker in self.workers.drain(..) {
            worker.join().expect("workers catch translation panics");
        }
    }
}

pub struct Request {
    pub segments: Vec<Vec<TokenId>>,
    pub mode: Arc<Mode>,
}

/// A request's number and the translation of each of its segments.
pub type Completed = (usize, Vec<Arc<Hypothesis>>);

struct Pending {
    hypotheses: Vec<Option<Arc<Hypothesis>>>,
    keys: Vec<Option<CacheKey>>,
    missing: usize,
}

/// One caller's requests in flight. Dropping it withdraws whatever has not
/// been started.
pub struct Call<'s> {
    service: &'s Service,
    cancel: &'s AtomicBool,
    id: CallId,
    reply: Sender<Result<Finished, WorkerPanic>>,
    results: Receiver<Result<Finished, WorkerPanic>>,
    requests: Vec<Pending>,
    ready: VecDeque<usize>,
    outstanding: usize,
}

impl Call<'_> {
    /// Submits requests, numbered consecutively over the life of the call.
    pub fn submit(&mut self, model: &Arc<Model>, requests: impl IntoIterator<Item = Request>) {
        let mut jobs = Vec::new();
        for Request { segments, mode } in requests {
            let request = self.requests.len();
            let context = Arc::new(segments);
            let mut pending = Pending {
                hypotheses: Vec::with_capacity(context.len()),
                keys: Vec::with_capacity(context.len()),
                missing: 0,
            };
            for index in 0..context.len() {
                let segment = Segment {
                    context: context.clone(),
                    index,
                    mode: mode.clone(),
                };
                let key = Cache::key(model, &segment);
                let cached = key.as_ref().and_then(|key| self.service.cache.get(key));
                if cached.is_none() {
                    pending.missing += 1;
                    jobs.push(Job {
                        segment,
                        ticket: Ticket {
                            request,
                            segment: index,
                        },
                        call: self.id,
                        reply: self.reply.clone(),
                    });
                }
                pending.hypotheses.push(cached);
                pending.keys.push(key);
            }
            if pending.missing == 0 {
                self.ready.push_back(request);
            }
            self.requests.push(pending);
        }
        self.outstanding += jobs.len();
        let wake_all = jobs.len() > 1;
        lock(&self.service.shared.queue).push(model, jobs);
        if wake_all {
            self.service.shared.work.notify_all();
        } else {
            self.service.shared.work.notify_one();
        }
    }

    /// Waits for the next request to complete, in any order. `None` once all
    /// submitted requests have been returned.
    pub fn next(&mut self) -> Result<Option<Completed>, TranslateError> {
        loop {
            if let Some(request) = self.ready.pop_front() {
                let hypotheses = std::mem::take(&mut self.requests[request].hypotheses);
                let hypotheses = hypotheses
                    .into_iter()
                    .map(|h| h.expect("a ready request has every hypothesis"))
                    .collect();
                return Ok(Some((request, hypotheses)));
            }
            if self.outstanding == 0 {
                return Ok(None);
            }
            if self.cancel.load(Ordering::Relaxed) {
                return Err(TranslateError::Cancelled);
            }
            let Finished { ticket, hypothesis } = self
                .results
                .recv()
                .expect("the call holds a sender itself")
                .map_err(TranslateError::Panicked)?;
            self.outstanding -= 1;
            let pending = &mut self.requests[ticket.request];
            if let Some(key) = pending.keys[ticket.segment].take() {
                self.service.cache.store(key, hypothesis.clone());
            }
            pending.hypotheses[ticket.segment] = Some(hypothesis);
            pending.missing -= 1;
            if pending.missing == 0 {
                self.ready.push_back(ticket.request);
            }
        }
    }
}

impl Drop for Call<'_> {
    fn drop(&mut self) {
        if self.outstanding > 0 {
            lock(&self.service.shared.queue).withdraw(self.id);
        }
    }
}

impl std::fmt::Display for TranslateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("translation cancelled"),
            Self::Panicked(WorkerPanic(message)) => f.write_str(message),
        }
    }
}
