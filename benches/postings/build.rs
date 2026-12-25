//! Compiles the competitors that `fetch.sh` put into `$POSTINGS_DIR/code`.

use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo::rerun-if-env-changed=POSTINGS_DIR");
    println!("cargo::rerun-if-changed=cpp");
    let dir =
        env::var("POSTINGS_DIR").expect("set POSTINGS_DIR to the directory given to fetch.sh");
    let code = PathBuf::from(dir).join("code");
    let gen_dir = PathBuf::from(env::var("OUT_DIR").unwrap()).join("include");
    fs::create_dir_all(&gen_dir).unwrap();
    // What succinct's CMake writes on a machine with SSE4.2.
    fs::write(
        gen_dir.join("succinct_config.hpp"),
        "#pragma once\n#define SUCCINCT_USE_LIBCXX 0\n#define SUCCINCT_USE_INTRINSICS 1\n\
         #define SUCCINCT_USE_POPCNT 1\n",
    )
    .unwrap();

    // The flags of the authors' own builds: -O3 -march=native.
    let base = || {
        let mut b = cc::Build::new();
        b.cpp(true)
            .opt_level(3)
            .flag("-march=native")
            .define("NDEBUG", None)
            .warnings(false);
        b
    };
    base()
        .std("c++14")
        .include(code.join("s_indexes/include"))
        .file("cpp/sliced.cpp")
        .compile("sliced");
    base()
        .std("c++14")
        .include(code.join("tries/include"))
        .include(code.join("sdsl-lite/include"))
        .files(["cpp/trie.cpp", "cpp/trie_plain.cpp"])
        .files(
            [
                "bits",
                "util",
                "memory_management",
                "ram_fs",
                "ram_filebuf",
                "sfstream",
                "io",
                "config",
            ]
            .map(|f| code.join(format!("sdsl-lite/lib/{f}.cpp"))),
        )
        .compile("trie");
    base()
        .std("c++14")
        .include(code.join("pef"))
        .include(gen_dir)
        .file("cpp/pef.cpp")
        .compile("pef");
}
