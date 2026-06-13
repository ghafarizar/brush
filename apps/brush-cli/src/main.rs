#![cfg(not(target_family = "wasm"))]

use anyhow::{Context, anyhow};
use brush_cli::Cli;
use brush_process::create_process;
use clap::Parser;

fn main() -> Result<(), anyhow::Error> {
    let cli = Cli::parse();

    if cli.with_viewer {
        return Err(anyhow!(
            "`brush-cli` is headless only. Use `brush-app` if you need the viewer."
        ));
    }

    let source = cli
        .source
        .context("`--source` is required for headless runs")?;
    let verbose = cli.verbose;
    let train_stream = cli.train_stream;

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to initialize tokio runtime")
        .block_on(async move {
            brush_process::burn_init_setup().await;

            let process = create_process(source, {
                let cli_config = train_stream.clone();
                move |init| async move {
                    Some(brush_process::args_file::merge_configs(&init, &cli_config))
                }
            });

            brush_cli::run_cli_ui(process, train_stream, verbose).await
        })
}

#[cfg(target_family = "wasm")]
fn main() {}
