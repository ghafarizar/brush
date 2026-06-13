#![recursion_limit = "256"]
#![cfg(not(target_family = "wasm"))]

use brush_async::Actor;
use brush_process::DataSource;
use brush_process::RunningProcess;
use brush_process::config::TrainStreamConfig;
use brush_process::message::ProcessMessage;
use brush_process::message::TrainMessage;

use clap::{ArgAction, Error, Parser, builder::ArgPredicate, error::ErrorKind};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use indicatif_log_bridge::LogWrapper;
use std::io::IsTerminal;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tracing::trace_span;

#[derive(Parser)]
#[command(
    author,
    version,
    arg_required_else_help = false,
    about = "Brush - universal splats"
)]
pub struct Cli {
    /// Source to load from (path or URL).
    #[arg(value_name = "PATH_OR_URL")]
    pub source: Option<DataSource>,

    #[arg(
        long,
        default_value = "true",
        default_value_if("source", ArgPredicate::IsPresent, "false"),
        help = "Spawn a viewer to visualize the training"
    )]
    pub with_viewer: bool,

    #[arg(
        short,
        long,
        action = ArgAction::Count,
        help = "Increase log detail. Non-interactive runs automatically switch to line-based progress logging."
    )]
    pub verbose: u8,

    #[clap(flatten)]
    pub train_stream: TrainStreamConfig,
}

impl Cli {
    pub fn validate(self) -> Result<Self, Error> {
        if !self.with_viewer && self.source.is_none() {
            return Err(Error::raw(
                ErrorKind::MissingRequiredArgument,
                "When --with-viewer is false, --source must be provided",
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputMode {
    Interactive,
    Plain,
}

struct InteractiveUi {
    main_spinner: ProgressBar,
    stats_spinner: ProgressBar,
    train_progress: ProgressBar,
    eval_spinner: ProgressBar,
}

#[derive(Default)]
struct PlainProgressState {
    last_splat_count: Option<u32>,
    last_progress_iter: Option<u32>,
    last_progress_at: Option<Instant>,
    last_lod_progress: Option<(u32, u32)>,
}

fn choose_output_mode(verbose: u8) -> OutputMode {
    if verbose > 0 || !std::io::stdout().is_terminal() {
        OutputMode::Plain
    } else {
        OutputMode::Interactive
    }
}

fn default_log_level(output_mode: OutputMode, verbose: u8) -> &'static str {
    match verbose {
        0 if output_mode == OutputMode::Interactive => "warn",
        0 | 1 => "info",
        2 => "debug",
        _ => "trace",
    }
}

fn progress_log_interval(total_iters: u32, verbose: u8) -> u32 {
    if verbose > 0 {
        25
    } else {
        (total_iters / 200).clamp(100, 1000)
    }
}

fn should_log_progress(
    state: &PlainProgressState,
    iter: u32,
    total_iters: u32,
    lod_progress: Option<(u32, u32)>,
    verbose: u8,
) -> bool {
    let log_every_steps = progress_log_interval(total_iters, verbose);
    let log_every_time = if verbose > 0 {
        Duration::from_secs(2)
    } else {
        Duration::from_secs(10)
    };

    if iter >= total_iters
        || state.last_progress_at.is_none()
        || state.last_lod_progress != lod_progress
    {
        return true;
    }

    if iter.saturating_sub(state.last_progress_iter.unwrap_or_default()) >= log_every_steps {
        return true;
    }

    state
        .last_progress_at
        .is_some_and(|at| at.elapsed() >= log_every_time)
}

fn format_phase(lod_progress: Option<(u32, u32)>) -> String {
    match lod_progress {
        Some((lod, total_lods)) => format!("lod {lod}/{total_lods}"),
        None => "train".to_owned(),
    }
}

fn format_progress_message(
    total_iters: u32,
    start_iter: u32,
    iter: u32,
    total_elapsed: Duration,
    lod_progress: Option<(u32, u32)>,
    splat_count: Option<u32>,
) -> String {
    let progress_pct = if total_iters > 0 {
        iter as f64 * 100.0 / total_iters as f64
    } else {
        0.0
    };
    let completed_this_run = iter.saturating_sub(start_iter);
    let it_per_sec = if total_elapsed.as_secs_f64() > 0.0 {
        completed_this_run as f64 / total_elapsed.as_secs_f64()
    } else {
        0.0
    };
    let eta = if it_per_sec > 0.0 {
        Duration::from_secs_f64(total_iters.saturating_sub(iter) as f64 / it_per_sec)
    } else {
        Duration::from_secs(0)
    };
    let splat_suffix = splat_count
        .map(|count| format!(" | splats {count}"))
        .unwrap_or_default();

    format!(
        "progress {iter}/{total_iters} ({progress_pct:.1}%) | phase {} | elapsed {} | eta {} | {:.1} it/s{splat_suffix}",
        format_phase(lod_progress),
        humantime::format_duration(total_elapsed),
        humantime::format_duration(eta),
        it_per_sec,
    )
}

fn log_train_config(config: &TrainStreamConfig) {
    let train = &config.train_config;
    let process = &config.process_config;
    let lod_summary = if train.lod_levels > 0 {
        format!(
            ", {} lod levels x {} steps",
            train.lod_levels, train.lod_refine_steps
        )
    } else {
        String::new()
    };

    log::info!(
        "Training config: {} total steps ({} base{}) | refine every {} | eval every {} | export every {} | max splats {} | sh degree {} | seed {} | export path {}/{}",
        train.total_iters(),
        train.total_train_iters,
        lod_summary,
        train.refine_every,
        process.eval_every,
        process.export_every,
        train.max_splats,
        config.model_config.sh_degree,
        process.seed,
        process.export_path,
        process.export_name,
    );

    if process.start_iter > 0 {
        log::info!("Resuming training from iteration {}", process.start_iter);
    }
}

fn build_interactive_ui(
    sp: &MultiProgress,
    train_stream_config: &TrainStreamConfig,
) -> InteractiveUi {
    let main_spinner = ProgressBar::new_spinner().with_style(
        ProgressStyle::with_template("{spinner:.blue} {msg}")
            .expect("Invalid indacitif config")
            .tick_strings(&[
                "🖌️      ",
                "█🖌️     ",
                "▓█🖌️    ",
                "░▓█🖌️   ",
                "•░▓█🖌️  ",
                "·•░▓█🖌️ ",
                " ·•░▓🖌️ ",
                "  ·•░🖌️ ",
                "   ·•🖌️ ",
                "    ·🖌️ ",
                "     🖌️ ",
                "    🖌️ █",
                "   🖌️ █▓",
                "  🖌️ █▓░",
                " 🖌️ █▓░•",
                "🖌️ █▓░•·",
                "🖌️ ▓░•· ",
                "🖌️ ░•·  ",
                "🖌️ •·   ",
                "🖌️ ·    ",
                "🖌️      ",
            ]),
    );

    let stats_spinner = ProgressBar::new_spinner().with_style(
        ProgressStyle::with_template("{spinner:.blue} {msg}")
            .expect("Invalid indicatif config")
            .tick_strings(&["ℹ️", "ℹ️"]),
    );

    let train_progress = {
        let tc = &train_stream_config.train_config;
        let bar = ProgressBar::new(tc.total_iters() as u64)
        .with_style(
            ProgressStyle::with_template(
                "[{elapsed}] {bar:40.cyan/blue} {pos:>7}/{len:7} {msg} ({per_sec}, {eta} remaining)",
            )
            .expect("Invalid indicatif config").progress_chars("◍○○"),
        )
        .with_message("Steps");
        sp.add(bar)
    };

    let main_spinner = sp.add(main_spinner);
    main_spinner.enable_steady_tick(Duration::from_millis(120));

    let eval_spinner = sp.add(
        ProgressBar::new_spinner().with_style(
            ProgressStyle::with_template("{spinner:.blue} {msg}")
                .expect("Invalid indicatif config")
                .tick_strings(&["✅", "✅"]),
        ),
    );

    let stats_spinner = sp.add(stats_spinner);

    InteractiveUi {
        main_spinner,
        stats_spinner,
        train_progress,
        eval_spinner,
    }
}

/// Run the CLI: pin the trainer stream to a dedicated [`Actor`] thread,
/// drive the indicatif UI on the main task.
pub async fn run_cli_ui(
    mut process: RunningProcess,
    #[allow(unused)] train_stream_config: TrainStreamConfig,
    verbose: u8,
) -> Result<(), anyhow::Error> {
    let output_mode = choose_output_mode(verbose);

    // Initialize the logger with indicatif integration to prevent
    // progress bars from clobbering log output.
    let sp = {
        let default_log_level = default_log_level(output_mode, verbose);
        let mut builder = env_logger::Builder::from_env(
            env_logger::Env::default().default_filter_or(default_log_level),
        );
        builder.target(env_logger::Target::Stdout);
        let logger = builder.build();
        let level = logger.filter();
        let multi = MultiProgress::new();

        LogWrapper::new(multi.clone(), logger)
            .try_init()
            .expect("Failed to initialize logger");
        log::set_max_level(level);

        multi
    };

    // Pump the trainer stream from a dedicated Actor thread; the
    // indicatif UI loop below consumes its output on the main task.
    let (tx, mut messages) = mpsc::unbounded_channel();
    let trainer = Actor::new("cli-trainer");
    trainer
        .run(move || async move {
            while let Some(msg) = process.stream.next().await {
                if tx.send(msg).is_err() {
                    break;
                }
            }
        })
        .detach();

    // Hold the actor for the lifetime of the UI loop; dropping it
    // would kill the pump.
    let _trainer = trainer;

    let interactive = (output_mode == OutputMode::Interactive)
        .then(|| build_interactive_ui(&sp, &train_stream_config));

    if let Some(ui) = interactive.as_ref() {
        ui.eval_spinner.set_message("waiting for dataset...");
        ui.stats_spinner.set_message("Starting up");
    } else {
        log::info!("Plain log mode enabled for headless progress output");
    }

    log::info!("Starting up");

    if cfg!(debug_assertions) {
        let _ =
            sp.println("ℹ️  running in debug mode, compile with --release for best performance");
    }

    #[allow(unused_mut)]
    let mut duration = Duration::from_secs(0);
    let total_iters = train_stream_config.train_config.total_iters();
    let start_iter = train_stream_config.process_config.start_iter;
    let mut plain_progress = PlainProgressState::default();

    while let Some(msg) = messages.recv().await {
        let _span = trace_span!("CLI UI").entered();

        let msg = match msg {
            Ok(msg) => msg,
            Err(error) => {
                // Don't print the error here. It'll bubble up and be printed as output.
                let _ = sp.println("❌ Encountered an error");
                return Err(error);
            }
        };

        match msg {
            ProcessMessage::NewProcess => {
                if let Some(ui) = interactive.as_ref() {
                    ui.main_spinner.set_message("Starting process...");
                }
            }
            ProcessMessage::StartLoading { name, training, .. } => {
                if !training {
                    // Display a big warning saying viewing splats from the CLI doesn't make sense.
                    let _ = sp.println("❌ Only training is supported in the CLI (try passing --with-viewer to view a splat)");
                    break;
                }
                if let Some(ui) = interactive.as_ref() {
                    ui.main_spinner.set_message(format!("Loading {name}..."));
                } else {
                    log::info!("Loading {name}...");
                }
            }
            ProcessMessage::SplatsUpdated { num_splats, .. } => {
                plain_progress.last_splat_count = Some(num_splats);
            }
            ProcessMessage::TrainMessage(train) => match train {
                TrainMessage::TrainConfig { config } => {
                    if output_mode == OutputMode::Plain {
                        log_train_config(config.as_ref());
                    }
                }
                TrainMessage::Dataset { dataset } => {
                    let train_views = dataset.train.views.len();
                    let eval_views = dataset.eval.as_ref().map_or(0, |v| v.views.len());
                    log::info!(
                        "Loaded dataset with {train_views} training, {eval_views} eval views",
                    );
                    if let Some(ui) = interactive.as_ref() {
                        ui.main_spinner.set_message(format!(
                            "Loading dataset with {train_views} training, {eval_views} eval views",
                        ));
                        if eval_views > 0 {
                            ui.eval_spinner.set_message(format!(
                                "evaluating {} views every {} steps",
                                eval_views, train_stream_config.process_config.eval_every,
                            ));
                        } else {
                            ui.eval_spinner.finish_and_clear();
                        }
                    }
                }
                TrainMessage::TrainStep {
                    iter,
                    total_elapsed,
                    lod_progress,
                    ..
                } => {
                    if let Some(ui) = interactive.as_ref() {
                        if let Some((lod, total_lods)) = lod_progress {
                            ui.main_spinner
                                .set_message(format!("LOD {lod}/{total_lods}"));
                        } else {
                            ui.main_spinner.set_message("Training");
                        }
                        ui.train_progress.set_position(iter as u64);
                    } else if should_log_progress(
                        &plain_progress,
                        iter,
                        total_iters,
                        lod_progress,
                        verbose,
                    ) {
                        log::info!(
                            "{}",
                            format_progress_message(
                                total_iters,
                                start_iter,
                                iter,
                                total_elapsed,
                                lod_progress,
                                plain_progress.last_splat_count,
                            )
                        );
                        plain_progress.last_progress_iter = Some(iter);
                        plain_progress.last_progress_at = Some(Instant::now());
                        plain_progress.last_lod_progress = lod_progress;
                    }
                    duration = total_elapsed;
                }
                TrainMessage::RefineStep {
                    cur_splat_count,
                    iter,
                    ..
                } => {
                    plain_progress.last_splat_count = Some(cur_splat_count);
                    if let Some(ui) = interactive.as_ref() {
                        ui.stats_spinner
                            .set_message(format!("Current splat count {cur_splat_count}"));
                    }
                    log::info!("Refine iter {iter}, {cur_splat_count} splats.");
                }
                TrainMessage::EvalResult {
                    iter,
                    avg_psnr,
                    avg_ssim,
                } => {
                    log::info!("Eval iter {iter}: PSNR {avg_psnr}, ssim {avg_ssim}");

                    if let Some(ui) = interactive.as_ref() {
                        ui.eval_spinner.set_message(format!(
                            "Eval iter {iter}: PSNR {avg_psnr}, ssim {avg_ssim}"
                        ));
                    }
                }
                TrainMessage::DoneTraining => {
                    if output_mode == OutputMode::Plain {
                        log::info!("Training loop completed");
                    }
                }
            },
            ProcessMessage::DoneLoading => {
                log::info!("Completed loading.");
                if let Some(ui) = interactive.as_ref() {
                    ui.main_spinner.set_message("Completed loading");
                    ui.stats_spinner.set_message("Completed loading");
                }
            }
            ProcessMessage::Warning { error } => {
                log::warn!("{error}");
                sp.println(format!("⚠️: {error}"))?;
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }

    let duration_secs = Duration::from_secs(duration.as_secs());
    let _ = sp.println(format!(
        "Training took {}",
        humantime::format_duration(duration_secs)
    ));

    log::info!(
        "Done training! Took {:?}.",
        humantime::format_duration(duration_secs)
    );

    Ok(())
}
