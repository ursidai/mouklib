//! Find a request by ID, then compare its latency with the surrounding traffic.
//! Run with `cargo run --example request_latency`.

use mouklib::analytics::TimeSeriesU32;
use mouklib::hash::mix64;
use mouklib::image::{Bundle, BundleWriter, Image};
use mouklib::search::FrozenMapU64;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Four requests per second. The external IDs are unrelated to row order.
    let timestamps: Vec<_> = (0..100u64).map(|row| row / 4).collect();
    let latency_ms: Vec<_> = (0..100u32).map(|row| 1 + row % 40).collect();
    let ids: Vec<_> = (0..100u64).map(|row| (mix64(row), row)).collect();
    let lookup = FrozenMapU64::try_from_pairs(&ids)?;
    let series = TimeSeriesU32::from_sorted(&timestamps, &latency_ms);

    // The map stores original row numbers. Its internal slots can change
    // when rebuilding, so write both indexes from the same snapshot.
    let mut bytes = Vec::new();
    let mut writer = BundleWriter::new(&mut bytes);
    writer.add("by_id", &lookup)?;
    writer.add("latency_ms", &series)?;
    writer.finish()?;

    let bundle = Bundle::open(&Image::copy_from(&bytes))?;
    bundle.verify()?;
    let by_id: FrozenMapU64 = bundle.get("by_id")?.unwrap();
    let latency: TimeSeriesU32 = bundle.get("latency_ms")?.unwrap();

    let request = mix64(79);
    let row = usize::try_from(by_id.get(request).unwrap())?;
    let (second, millis) = latency.get(row).unwrap();
    let rows = latency.rows(second.saturating_sub(9)..=second);
    let n = rows.len();
    // This window includes the request. Nearest-rank p95 is the
    // (n - floor(n / 20))-th value when counting from one.
    let p95 = latency
        .values()
        .kth_smallest(rows.clone(), n - n / 20 - 1)
        .unwrap();
    let slow = latency.values().count(rows, 35..);

    assert_eq!((millis, n, p95, slow), (40, 40, 38, 6));
    println!(
        "Request took {millis} ms. Over the last 10 seconds, p95 was {p95} ms and {slow} of {n} requests took at least 35 ms."
    );
    Ok(())
}
