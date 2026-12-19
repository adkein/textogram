use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use textogram::{
    bin_edges, category_rows, count_bins, count_categories, numeric_rows, parse_numbers, render, Binning, Style, YScale,
};

#[derive(Clone, Copy, ValueEnum)]
enum Scale {
    Lin,
    Log,
}

/// Text-based histograms of numbers (or categories) read one per line.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Input file; standard input if omitted or `-`
    infile: Option<PathBuf>,

    /// Bin edges, instead of equal-width bins
    #[arg(short, long, num_args = 2.., value_name = "EDGE", allow_negative_numbers = true)]
    bins: Option<Vec<f64>>,

    /// Count each distinct line instead of binning numbers
    #[arg(short, long)]
    categorical: bool,

    /// Text the bars are drawn with
    #[arg(short = 'C', long = "char", default_value = "#", value_name = "TEXT")]
    bar: String,

    /// Longest bar, in repetitions of --char
    #[arg(long, visible_alias = "width", default_value_t = 50, value_name = "N")]
    height: usize,

    /// Lower edge of the bins; smaller values are counted on a separate line
    #[arg(short = 'a', long, allow_negative_numbers = true, value_name = "X")]
    min: Option<f64>,

    /// Upper edge of the bins; larger values are counted on a separate line
    #[arg(short = 'z', long, allow_negative_numbers = true, value_name = "X")]
    max: Option<f64>,

    /// Number of equal-width bins
    #[arg(short, long = "num-bins", default_value_t = 10, value_name = "N")]
    num_bins: usize,

    /// Bar length scale
    #[arg(short, long, value_enum, default_value = "lin")]
    yscale: Scale,

    /// Title, boxed above the histogram
    #[arg(long)]
    title: Option<String>,

    /// Hide the percentage and count after each bar
    #[arg(long)]
    no_counts: bool,

    /// Also draw the histogram as a PNG and open it [default file: out.png]
    #[cfg(feature = "png")]
    #[arg(long, value_name = "FILE", num_args = 0..=1, require_equals = true, default_missing_value = "out.png")]
    png: Option<PathBuf>,

    /// Accepted for compatibility; categories no longer need it
    #[arg(short, long, hide = true)]
    everything: bool,

    /// Accepted for compatibility; counts are shown unless --no-counts
    #[arg(long, hide = true)]
    with_counts: bool,
}

fn read_input(infile: &Option<PathBuf>) -> Result<Vec<u8>, String> {
    let mut input = Vec::new();
    match infile.as_ref().filter(|p| p.as_os_str() != "-") {
        Some(path) => input = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?,
        None => {
            let stdin = std::io::stdin();
            if stdin.is_terminal() {
                eprintln!("textogram: reading numbers from standard input, one per line (Ctrl-D to end)");
            }
            stdin.lock().read_to_end(&mut input).map_err(|e| format!("standard input: {e}"))?;
        }
    }
    Ok(input)
}

fn run(args: Args) -> Result<(), String> {
    if args.height == 0 {
        return Err("--height must be at least 1".into());
    }
    let input = read_input(&args.infile)?;
    let style = Style {
        width: args.height,
        bar: if args.bar.is_empty() { "#".into() } else { args.bar.clone() },
        counts: !args.no_counts,
        yscale: match args.yscale {
            Scale::Lin => YScale::Lin,
            Scale::Log => YScale::Log,
        },
        title: args.title.clone(),
    };

    if args.categorical {
        let categories = count_categories(&input);
        if categories.is_empty() {
            return Err("no data".into());
        }
        let total = categories.iter().map(|(_, n)| n).sum();
        print!("{}", render(&category_rows(&categories), total, &style));
        #[cfg(feature = "png")]
        if let Some(path) = &args.png {
            textogram::png::categories(path, &categories, style.yscale, args.title.as_deref())?;
            open(path);
        }
        return Ok(());
    }

    let numbers = parse_numbers(&input);
    if numbers.skipped > 0 {
        let s = if numbers.skipped == 1 { "" } else { "s" };
        eprintln!("textogram: skipped {} line{s} that aren't numbers", numbers.skipped);
    }
    if numbers.values.is_empty() {
        return Err("no numbers found".into());
    }
    let binning = Binning { edges: args.bins.clone(), num_bins: args.num_bins, min: args.min, max: args.max };
    let edges = bin_edges(&numbers.values, &binning)?;
    let counts = count_bins(&numbers.values, &edges);
    print!("{}", render(&numeric_rows(&edges, &counts), numbers.values.len() as u64, &style));
    #[cfg(feature = "png")]
    if let Some(path) = &args.png {
        textogram::png::numeric(path, &edges, &counts.counts, style.yscale, args.title.as_deref())?;
        open(path);
    }
    Ok(())
}

#[cfg(feature = "png")]
fn open(path: &std::path::Path) {
    let opener = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    if let Err(e) = std::process::Command::new(opener).arg(path).status() {
        eprintln!("textogram: wrote {} but couldn't open it: {e}", path.display());
    }
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("textogram: {message}");
            ExitCode::FAILURE
        }
    }
}
