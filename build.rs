//! 构建脚本：项目内自包含 sm70 原生库（native/onecat + native/sm70）。
//!
//! - 默认（无 `sm70` 特性）：完全无操作，不查找 CUDA、不链接任何库，保证
//!   没有 GPU 工具链的机器可以 `cargo build/check/test`。
//! - `sm70` 特性：
//!   1. 项目内 `native/CMakeLists.txt` 编译全部原生源码为 `libh3rt_sm70.so`
//!      （自包含最小 1CatRT 运行时 + H3 补充内核）；不再要求、也不读取
//!      `ONECAT_SM70_LIB_DIR` 或任何服务器库路径。
//!   2. 若设置了 `H3RT_NATIVE_PREBUILT_DIR`（或兼容旧名
//!      `H3RT_NATIVE_LIB_DIR`）且目录含 `libh3rt_sm70.so`，则跳过构建直接
//!      链接该预编译产物。
//!   3. Linux 且找到 CMake 与 CUDA 工具链（`nvcc`）时执行 CMake 配置+
//!      构建，并链接构建产物、写入 rpath。系统级依赖仅 CUDA Toolkit
//!      （cudart/cuBLAS）；NCCL 运行期 dlopen，不链接。
//!   4. 非 Linux（如本机 Mac）或缺少工具链时只发 `cargo:warning` 并跳过
//!      链接：`cargo check --features sm70` 仍可用于 rustc 类型检查，但
//!      `cargo test --features sm70` 会在链接期缺符号——这是预期行为，
//!      不代表 CUDA 已编译。

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let sm70 = std::env::var_os("CARGO_FEATURE_SM70").is_some() || cfg!(feature = "sm70");
    if !sm70 {
        return;
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let native = manifest.join("native");
    // 任何 native 源文件变化都触发重新构建。
    emit_rerun_for_tree(&native);
    for name in [
        "CARGO_FEATURE_SM70",
        "H3RT_NATIVE_PREBUILT_DIR",
        "H3RT_NATIVE_LIB_DIR",
        "H3RT_CUDA_ARCHITECTURES",
        "CUDACXX",
        "CMAKE",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }

    // 可选预编译产物（仅显式指定时）。
    for env_name in ["H3RT_NATIVE_PREBUILT_DIR", "H3RT_NATIVE_LIB_DIR"] {
        if let Some(dir) = std::env::var_os(env_name) {
            let dir = PathBuf::from(dir);
            if dir.join("libh3rt_sm70.so").is_file() {
                link_native_dir(&dir);
                return;
            }
            println!(
                "cargo:warning={env_name}={} 不含 libh3rt_sm70.so，忽略并继续项目内构建",
                dir.display()
            );
        }
    }

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    let host_linux = host.contains("linux");
    if target_os != "linux" || !host_linux {
        println!("cargo:warning=sm70 特性已开启，但当前目标 ({host}->{target_os}) 非 Linux；");
        println!(
            "cargo:warning=跳过 native 构建与链接（仅 rustc 类型检查；sm70 代码未编译，CUDA 待在目标机验证）"
        );
        return;
    }

    let cmake = std::env::var("CMAKE").unwrap_or_else(|_| String::from("cmake"));
    if !tool_available(&cmake, "--version") {
        println!("cargo:warning=未找到 cmake，跳过 native 构建与链接（仅 rustc 类型检查）");
        return;
    }
    let nvcc = find_nvcc();
    if nvcc.is_none() {
        println!(
            "cargo:warning=未找到 nvcc/CUDA 工具链，跳过 native 构建与链接（仅 rustc 类型检查）"
        );
        return;
    }
    let nvcc_path = nvcc.expect("find_nvcc 已判定存在");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let build_dir = out_dir.join("native-build");
    let mut configure = Command::new(&cmake);
    configure
        .arg("-S")
        .arg(&native)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg(format!("-DCMAKE_CUDA_COMPILER={}", nvcc_path.display()));
    if let Ok(arch) = std::env::var("H3RT_CUDA_ARCHITECTURES") {
        configure.arg(format!("-DCMAKE_CUDA_ARCHITECTURES={arch}"));
    }
    run_cmake(configure, "配置", &build_dir);

    let jobs = std::env::var("NUM_JOBS").unwrap_or_else(|_| String::from("4"));
    let mut build = Command::new(&cmake);
    build
        .arg("--build")
        .arg(&build_dir)
        .arg("--config")
        .arg("Release")
        .arg("--parallel")
        .arg(&jobs);
    run_cmake(build, "构建", &build_dir);

    let lib = build_dir.join("libh3rt_sm70.so");
    if !lib.is_file() {
        panic!(
            "sm70 原生库构建成功但未找到 {}（期望 CMake 产物 libh3rt_sm70.so）",
            lib.display()
        );
    }
    link_native_dir(&build_dir);
    // 尽力为测试二进制附加 CUDA 系统库路径（若可由 nvcc 位置推出）。
    if let Some(cuda_lib) = nvcc_path
        .parent()
        .and_then(|bin| bin.parent())
        .map(|root| root.join("lib64"))
    {
        if cuda_lib.is_dir() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
        }
    }
}

fn run_cmake(mut cmd: Command, what: &str, build_dir: &Path) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("sm70 原生库 CMake {what}无法启动: {e}"));
    if !status.success() {
        panic!(
            "sm70 原生库 CMake {what}失败（{}），构建目录 {}",
            status,
            build_dir.display()
        );
    }
}

fn tool_available(program: &str, probe_arg: &str) -> bool {
    Command::new(program)
        .arg(probe_arg)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn find_nvcc() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("CUDACXX") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if tool_available("nvcc", "--version") {
        return Some(PathBuf::from("nvcc"));
    }
    let default = PathBuf::from("/usr/local/cuda/bin/nvcc");
    if default.is_file() {
        return Some(default);
    }
    None
}

fn link_native_dir(dir: &Path) {
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib=h3rt_sm70");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
}

fn emit_rerun_for_tree(dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            emit_rerun_for_tree(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}
