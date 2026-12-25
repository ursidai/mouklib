//! A separate test binary keeps changes to the working directory local to this test.

use mouklib::prolly::{ProllyStore, ProllyTree};
use std::{env, fs, io};

#[test]
fn compact_relative_path_after_chdir() -> io::Result<()> {
    let original = env::current_dir()?;
    let dir = env::temp_dir().join(format!("mouklib-store-cwd-{}", std::process::id()));
    fs::create_dir(&dir)?;
    fs::create_dir(dir.join("other"))?;
    let unrelated = dir.join("other/s");
    fs::write(&unrelated, b"unrelated")?;

    env::set_current_dir(&dir)?;
    let mut store = ProllyStore::<u64>::open("s")?;
    store.commit("initial", &ProllyTree::new())?;
    env::set_current_dir("other")?;
    store.compact()?;
    store.commit("next", &ProllyTree::new())?;
    drop(store);
    env::set_current_dir(original)?;

    assert!(fs::read(unrelated)? == b"unrelated");
    let store = ProllyStore::<u64>::open(dir.join("s"))?;
    assert!(store.checkout("next")?.is_some());
    drop(store);
    fs::remove_dir_all(dir)
}
