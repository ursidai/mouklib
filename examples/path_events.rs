//! Look up an event by its original request ID, then count traffic under its
//! directory in a time window. Run with `cargo run --example path_events`.

use mouklib::dictionary::LoudsDictionary;
use mouklib::frozen::FrozenMapU64;
use mouklib::image::{Bundle, BundleWriter, Image};
use mouklib::wavelet::TimeSeriesU32;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Row numbers refer to observations. Path IDs refer to distinct names.
    let timestamps = [9, 10, 10, 11, 12, 12];
    let requests = [101u64, 42, 9, 921, 15, 203];
    let paths = [
        "img/a",
        "docs/index",
        "img/b",
        "img/a",
        "img/b",
        "img-old/c",
    ];
    let (dictionary, ids) = LoudsDictionary::encode(&paths);
    let events = TimeSeriesU32::from_sorted(&timestamps, &ids);
    let rows: Vec<_> = requests
        .iter()
        .enumerate()
        .map(|(row, &id)| (id, row as u64))
        .collect();
    let by_request = FrozenMapU64::try_from_pairs(&rows)?;

    // Keep the three indexes together. Adding a path can change other path IDs.
    let mut bytes = Vec::new();
    let mut writer = BundleWriter::new(&mut bytes);
    writer.add("paths", &dictionary)?;
    writer.add("events", &events)?;
    writer.add("by_request", &by_request)?;
    writer.finish()?;

    let bundle = Bundle::open(&Image::copy_from(&bytes))?;
    bundle.verify()?;
    let paths: LoudsDictionary = bundle.get("paths")?.unwrap();
    let events: TimeSeriesU32 = bundle.get("events")?.unwrap();
    let by_request: FrozenMapU64 = bundle.get("by_request")?.unwrap();

    let row = usize::try_from(by_request.get(921).unwrap())?;
    let (time, path_id) = events.get(row).unwrap();
    let key = paths.key(path_id).unwrap();
    let slash = key.iter().rposition(|&b| b == b'/').unwrap();
    let directory = &key[..=slash];

    // Search once for the directory, then count all matching IDs in one query.
    let count = events.count(time - 1..=time + 1, paths.prefix_range(directory));
    assert_eq!((time, key.as_slice(), count), (11, b"img/a".as_slice(), 3));
    println!(
        "Request 921 read {} at tick {time}.",
        std::str::from_utf8(&key)?
    );
    println!(
        "{count} requests under {} in ticks 10 through 12.",
        std::str::from_utf8(directory)?
    );
    Ok(())
}
