//! Compile CUDA C++ code when enabled, and set Windows build options.

use std::env;

#[cfg(feature = "cuda")]
use cuda_setup::{GpuArchitecture, build_ptx};
use winresource::WindowsResource;

fn main() {
    backend_versions();

    println!("cargo:rustc-check-cfg=cfg(cuest)");
    if cfg!(feature = "cuda")
        && matches!(
            env::var("CARGO_CFG_TARGET_OS").as_deref(),
            Ok("linux" | "windows")
        )
    {
        println!("cargo:rustc-cfg=cuest");
    }

    #[cfg(feature = "cuda")]
    build_ptx(
        // Select the min supported GPU architecture.
        GpuArchitecture::Rtx3,
        &[
            "src/cuda/cuda.cu",
            "src/cuda/util.cu",
            "src/cuda/wavefunction.cu",
        ],
        "molchanica",
    );

    // Windows reserves 1 MiB for the main thread, which runs the UI. Match Linux and macOS.
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/STACK:8388608");
    }

    if env::var_os("CARGO_CFG_WINDOWS").is_some() {
        WindowsResource::new()
            // This path can be absolute, or relative to your crate root.
            .set_icon("resources/icon.ico")
            .compile()
            .unwrap();
    }
}

fn backend_versions() {
    println!("cargo:rerun-if-changed=Cargo.lock");
    let lock = std::fs::read_to_string("Cargo.lock").expect("Read Cargo.lock");
    let lock: toml::Table = toml::from_str(&lock).expect("Parse Cargo.lock");

    for package in lock["package"].as_array().unwrap() {
        let name = package["name"].as_str().unwrap();
        if matches!(
            name,
            "axtb"
                | "axtb-gxtb"
                | "axtb-gfnff"
                | "hartree"
                | "dynamics"
                | "rustiq-chem-core"
                | "bio_tools"
        ) {
            let version = package["version"].as_str().unwrap();
            println!("cargo:rustc-env=MC_VERSION_{name}={version}");
        }
    }
}
