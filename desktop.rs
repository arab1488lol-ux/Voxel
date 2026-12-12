// Rust 2021: desktop runner for the same app code. `cargo run --release --example desktop`
fn main() {
    let event_loop = winit::event_loop::EventLoop::new().expect("event loop");
    voxel::app::run(event_loop);
}
