// Rust 2021: voxel game library. Shared by the desktop example and the Android activity.
pub mod app;
pub mod block;
pub mod chunk;
pub mod math;
pub mod mesh;
pub mod noise;
pub mod player;
pub mod render;
pub mod terrain;
pub mod ui;
pub mod world;

#[cfg(test)]
mod render_tests;
#[cfg(test)]
mod world_tests;

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(android: winit::platform::android::activity::AndroidApp) {
    use winit::event_loop::EventLoop;
    use winit::platform::android::EventLoopBuilderExtAndroid;

    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info));
    let event_loop = match EventLoop::builder().with_android_app(android).build() {
        Ok(el) => el,
        Err(e) => {
            log::error!("event loop: {e}");
            return;
        }
    };
    app::run(event_loop);
}
