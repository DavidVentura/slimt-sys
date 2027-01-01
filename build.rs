use std::env;
use std::path::PathBuf;

fn ruy_source_dir() -> PathBuf {
    let ruy = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("vendor/slimt/3rd-party/ruy");
    assert!(
        ruy.join("CMakeLists.txt").exists(),
        "ruy source not found at {} — run `git submodule update --init --recursive`",
        ruy.display(),
    );
    ruy
}

fn main() {
    println!("cargo:rerun-if-changed=bindings/ruy_shim.cpp");
    println!("cargo:rerun-if-changed=bindings/CMakeLists.txt");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=SLIMT_ENABLE_LTO");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let target = env::var("TARGET").unwrap();
    let host = env::var("HOST").unwrap();
    let is_android = target_os == "android";
    let is_x86 = target_arch == "x86_64" || target_arch == "x86";

    // Default to clang on x86 hosts: ~10 % faster than the system gcc on the
    // moby-dick benchmark, and clang's LLVM bitcode lines up with rust-lld so
    // we can also enable LTO without fat-object workarounds. Honor explicit
    // CC/CXX overrides; fall through to the cmake-rs default (gcc) elsewhere.
    let want_clang = env::var("CC").is_err()
        && env::var("CXX").is_err()
        && !is_android
        && target == host
        && std::path::Path::new("/usr/bin/clang").exists()
        && std::path::Path::new("/usr/bin/clang++").exists();
    if want_clang {
        unsafe {
            env::set_var("CC", "clang");
            env::set_var("CXX", "clang++");
        }
    }

    let mut config = cmake::Config::new("bindings");
    config
        .define("CMAKE_BUILD_TYPE", "Release")
        .define("RUY_SOURCE_DIR", ruy_source_dir().to_str().unwrap());

    // C++ LTO. On by default when the C++ compiler is clang (LLVM bitcode
    // matches rust-lld natively, ~8 % perf win on the moby-dick bench).
    // Opt out via SLIMT_ENABLE_LTO=0 / off / false.
    let lto_default = want_clang;
    let lto_env = env::var("SLIMT_ENABLE_LTO").ok();
    let enable_lto = match lto_env.as_deref() {
        Some("0") | Some("OFF") | Some("off") | Some("false") => false,
        Some(_) => true,
        None => lto_default,
    };
    if enable_lto {
        config.define("SLIMT_ENABLE_LTO", "ON");
    }

    if matches!(
        env::var("SLIMT_PROFILE_BUILD").as_deref(),
        Ok("1") | Ok("ON") | Ok("on") | Ok("true")
    ) {
        config.define("SLIMT_PROFILE_BUILD", "ON");
    }

    config.cxxflag("-Wno-unused-command-line-argument");

    // For Android, set in the calling environment:
    //   CMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake
    //   ANDROID_ABI=arm64-v8a   (or x86_64 / armeabi-v7a / x86)
    //   ANDROID_PLATFORM=android-21
    //   CMAKE_GENERATOR=Ninja   (cmake-rs reads this directly)
    //
    // For other cross-compiles, set CMAKE_SYSTEM_NAME / _PROCESSOR /
    // CMAKE_C_COMPILER / CMAKE_CXX_COMPILER yourself (or a toolchain
    // file).
    for var in [
        "CMAKE_TOOLCHAIN_FILE",
        "CMAKE_SYSTEM_NAME",
        "CMAKE_SYSTEM_PROCESSOR",
        "CMAKE_C_COMPILER",
        "CMAKE_CXX_COMPILER",
        "ANDROID_ABI",
        "ANDROID_PLATFORM",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
        if let Ok(value) = env::var(var) {
            config.define(var, &value);
        }
    }

    let dst = config.build();
    let build_dir = dst.join("build");

    println!("cargo:rustc-link-search=native={}", build_dir.display());
    for dir in [
        "ruy/ruy",
        "ruy/ruy/profiler",
        "ruy/third_party/cpuinfo",
        "ruy/third_party/cpuinfo/deps/clog",
    ] {
        println!(
            "cargo:rustc-link-search=native={}/{dir}",
            build_dir.display()
        );
    }

    println!("cargo:rustc-link-lib=static=ruy_shim");

    for lib in [
        "ruy_ctx",
        "ruy_context",
        "ruy_context_get_ctx",
        "ruy_frontend",
        "ruy_trmul",
        "ruy_prepare_packed_matrices",
        "ruy_system_aligned_alloc",
        "ruy_allocator",
        "ruy_block_map",
        "ruy_blocking_counter",
        "ruy_cpuinfo",
        "ruy_denormal",
        "ruy_thread_pool",
        "ruy_tune",
        "ruy_wait",
        "ruy_prepacked_cache",
        "ruy_apply_multiplier",
        "ruy_profiler_instrumentation",
    ] {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    if is_x86 {
        for lib in [
            "ruy_have_built_path_for_avx",
            "ruy_have_built_path_for_avx2_fma",
            "ruy_have_built_path_for_avx512",
            "ruy_kernel_avx",
            "ruy_kernel_avx2_fma",
            "ruy_kernel_avx512",
            "ruy_pack_avx",
            "ruy_pack_avx2_fma",
            "ruy_pack_avx512",
        ] {
            println!("cargo:rustc-link-lib=static={lib}");
        }
    } else {
        println!("cargo:rustc-link-lib=static=ruy_kernel_arm");
        println!("cargo:rustc-link-lib=static=ruy_pack_arm");
    }
    println!("cargo:rustc-link-lib=static=cpuinfo");
    println!("cargo:rustc-link-lib=static=clog");

    if is_android {
        println!("cargo:rustc-link-lib=c++_shared");
    } else if target_os == "macos" || target_os == "ios" {
        println!("cargo:rustc-link-lib=c++");
    } else if target_os != "windows" {
        println!("cargo:rustc-link-lib=stdc++");
    }

    if !is_android && target_os != "windows" {
        println!("cargo:rustc-link-lib=pthread");
    }
}
