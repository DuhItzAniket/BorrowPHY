//! Build script for `clasp-rx`: compiles `cpp/trt_shim.cpp` and links TensorRT when `cuda-trt` is enabled.

fn main() {
    println!("cargo:rerun-if-changed=cpp/trt_shim.h");
    println!("cargo:rerun-if-changed=cpp/trt_shim.cpp");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=TENSORRT_ROOT");

    #[cfg(feature = "cuda-trt")]
    {
        use std::path::PathBuf;
        use std::process::Command;

        let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR not set"));
        let cuda_root = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
        let trt_root = std::env::var("TENSORRT_ROOT").unwrap_or_else(|_| "/usr".into());
        let trt_inc = std::env::var("TENSORRT_INC_DIR")
            .unwrap_or_else(|_| format!("{trt_root}/include"));
        let trt_lib =
            std::env::var("TENSORRT_LIB_DIR").unwrap_or_else(|_| format!("{trt_root}/lib"));

        let obj_path = out_dir.join("trt_shim.o");
        let lib_path = out_dir.join("libtrt_shim.a");

        let status = Command::new("g++")
            .args([
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-fstack-protector-strong",
                "-D_FORTIFY_SOURCE=2",
                "-Wformat",
                "-Wformat-security",
                "-c",
                "cpp/trt_shim.cpp",
                "-o",
            ])
            .arg(&obj_path)
            .arg(format!("-I{cuda_root}/include"))
            .arg(format!("-I{trt_inc}"))
            .arg("-I/usr/include/x86_64-linux-gnu")
            .status()
            .expect("failed to invoke g++ to compile TensorRT C++ shim");
        assert!(status.success(), "g++ failed compiling cpp/trt_shim.cpp");

        let ar_status = Command::new("ar")
            .args(["rcs"])
            .arg(&lib_path)
            .arg(&obj_path)
            .status()
            .expect("failed to invoke ar for libtrt_shim.a");
        assert!(ar_status.success(), "ar failed archiving libtrt_shim.a");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native={cuda_root}/lib64");
        println!("cargo:rustc-link-search=native={trt_lib}");
        println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{trt_lib}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda_root}/lib64");
        println!("cargo:rustc-link-lib=static=trt_shim");
        println!("cargo:rustc-link-lib=nvinfer");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=stdc++");
    }
}
