//! Translations must not depend on how the work is scheduled. Uses the models
//! of `SLIMT_TEST_MODELS_DIR`, like the regression table.

use slimt_sys::{BlockingService, ModelArch, TranslationModel};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const INPUTS: &[&str] = &[
    "Hello, how are you?",
    "",
    "The quick brown fox jumps over the lazy dog, and nobody in the village was surprised.",
    "First sentence. Second sentence! A third one? Yes.",
    "12345",
    "He bought 3 apples for $4.50 on 12/05/2021.",
    "a",
    "line one\nline two\n\nline four",
    "\u{1F642} caf\u{e9} \u{65e5}\u{672c}",
    "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money \
     in my purse, and nothing particular to interest me on shore, I thought I would sail about \
     a little and see the watery part of the world.",
];

fn model(pair: &str) -> Option<TranslationModel> {
    let Some(base) = std::env::var_os("SLIMT_TEST_MODELS_DIR") else {
        eprintln!("SLIMT_TEST_MODELS_DIR not set; skipping");
        return None;
    };
    let dir = PathBuf::from(base).join(pair);
    let model = TranslationModel::with_arch(
        &dir.join(format!("model.{pair}.intgemm.alphas.bin")),
        &dir.join(format!("vocab.{pair}.spm")),
        &dir.join(format!("lex.50.50.{pair}.s2t.bin")),
        None,
        ModelArch::default(),
    );
    Some(model.unwrap_or_else(|e| panic!("load {pair}: {e}")))
}

fn many() -> Vec<&'static str> {
    INPUTS.iter().copied().cycle().take(400).collect()
}

#[test]
fn output_does_not_depend_on_workers_batching_or_cache() {
    let Some(model) = model("enes") else { return };
    let alone = BlockingService::with_workers(1, 0);
    let expected: Vec<String> = INPUTS
        .iter()
        .map(|input| alone.translate(&model, &[input]).remove(0))
        .collect();

    let inputs = many();
    for (workers, cache) in [(1, 0), (4, 0), (4, 1024), (3, 2)] {
        let service = BlockingService::with_workers(workers, cache);
        for round in 0..2 {
            let got = service.translate(&model, &inputs);
            assert_eq!(got.len(), inputs.len());
            for (i, got) in got.iter().enumerate() {
                assert_eq!(
                    got,
                    &expected[i % INPUTS.len()],
                    "input {i}, {workers} workers, cache {cache}, round {round}"
                );
            }
        }
    }
}

#[test]
fn concurrent_callers_get_their_own_results() {
    let (Some(enes), Some(fren)) = (model("enes"), model("fren")) else {
        return;
    };
    let service = BlockingService::with_workers(4, 64);
    let expected_es = service.translate(&enes, INPUTS);
    let expected_en = service.translate(&fren, INPUTS);
    let expected_pivot = service.pivot(&fren, &enes, INPUTS);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| assert_eq!(service.translate(&enes, INPUTS), expected_es));
            scope.spawn(|| assert_eq!(service.translate(&fren, INPUTS), expected_en));
            scope.spawn(|| assert_eq!(service.pivot(&fren, &enes, INPUTS), expected_pivot));
        }
    });
}

#[test]
fn progress_adds_up_to_the_whole_input() {
    let Some(model) = model("enes") else { return };
    let service = BlockingService::with_workers(4, 0);
    let (cancel, done) = (AtomicBool::new(false), AtomicUsize::new(0));
    let translations = service.translate_with_progress(&model, INPUTS, &cancel, |completed| {
        done.fetch_add(completed, Ordering::Relaxed);
    });
    assert_eq!(translations, Some(service.translate(&model, INPUTS)));
    let total: usize = INPUTS.iter().map(|input| input.len()).sum();
    assert_eq!(done.into_inner(), total);
}

#[test]
fn a_cancelled_call_returns_nothing_and_leaves_the_service_usable() {
    let Some(model) = model("enes") else { return };
    let service = BlockingService::with_workers(2, 0);
    let expected = service.translate(&model, INPUTS);
    let (cancel, calls) = (AtomicBool::new(false), AtomicUsize::new(0));
    let inputs = many();
    let cancelled = service.translate_with_progress(&model, &inputs, &cancel, |_| {
        calls.fetch_add(1, Ordering::Relaxed);
        cancel.store(true, Ordering::Relaxed);
    });
    assert_eq!(cancelled, None);
    assert!(calls.into_inner() < inputs.len());
    assert_eq!(service.translate(&model, INPUTS), expected);
}
