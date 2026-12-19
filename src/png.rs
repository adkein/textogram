//! The histogram as a PNG, for `--png`.

use std::path::Path;

use plotters::prelude::*;

use crate::YScale;

const SIZE: (u32, u32) = (1000, 600);
const BAR: RGBColor = RGBColor(31, 119, 180);

fn error(path: &Path, e: impl std::fmt::Display) -> String {
    format!("couldn't draw {}: {e}", path.display())
}

/// Numeric bins: bars span their edges on a numeric x axis.
pub fn numeric(path: &Path, edges: &[f64], counts: &[u64], yscale: YScale, title: Option<&str>) -> Result<(), String> {
    let bars: Vec<(f64, f64, u64)> = counts.iter().enumerate().map(|(i, &n)| (edges[i], edges[i + 1], n)).collect();
    let (lo, hi) = (edges[0], edges[edges.len() - 1]);
    // A single bin of identical values has no width; give it some so it can be drawn
    let (lo, hi) = if lo == hi { (lo - 0.5, hi + 0.5) } else { (lo, hi) };
    let bars: Vec<(f64, f64, u64)> =
        bars.into_iter().map(|(a, b, n)| if a == b { (lo, hi, n) } else { (a, b, n) }).collect();
    draw(path, lo..hi, &bars, yscale, title, "Value", |x| format!("{x}"))
}

/// Categories: one bar per category, named along the x axis.
pub fn categories(path: &Path, categories: &[(String, u64)], yscale: YScale, title: Option<&str>) -> Result<(), String> {
    let bars: Vec<(f64, f64, u64)> =
        categories.iter().enumerate().map(|(i, (_, n))| (i as f64 + 0.1, i as f64 + 0.9, *n)).collect();
    let names: Vec<String> = categories.iter().map(|(name, _)| name.clone()).collect();
    draw(path, 0.0..categories.len() as f64, &bars, yscale, title, "", move |x| {
        let i = x.floor();
        if (x - i - 0.5).abs() < 1e-9 && i >= 0.0 {
            names.get(i as usize).cloned().unwrap_or_default()
        } else {
            String::new()
        }
    })
}

fn draw(
    path: &Path,
    x_range: std::ops::Range<f64>,
    bars: &[(f64, f64, u64)],
    yscale: YScale,
    title: Option<&str>,
    x_desc: &str,
    x_label: impl Fn(&f64) -> String,
) -> Result<(), String> {
    let root = BitMapBackend::new(path, SIZE).into_drawing_area();
    root.fill(&WHITE).map_err(|e| error(path, e))?;
    let top = bars.iter().map(|b| b.2).max().unwrap_or(0).max(1) as f64;
    let n_bars = bars.len();

    macro_rules! chart {
        ($y_range:expr, $base:expr) => {{
            let mut chart = ChartBuilder::on(&root)
                .caption(title.unwrap_or("Histogram"), ("sans-serif", 34))
                .margin(20)
                .x_label_area_size(70)
                .y_label_area_size(100)
                .build_cartesian_2d(x_range.clone(), $y_range)
                .map_err(|e| error(path, e))?;
            let mut mesh = chart.configure_mesh();
            mesh.disable_x_mesh()
                .x_desc(x_desc)
                .y_desc("Count")
                .label_style(("sans-serif", 20))
                .axis_desc_style(("sans-serif", 24))
                .x_label_formatter(&x_label)
                // Counts are whole numbers; small ranges also get ticks in between, left unlabeled
                .y_label_formatter(&|y: &f64| if (y - y.round()).abs() < 1e-6 { format!("{:.0}", y.round()) } else { String::new() });
            if x_desc.is_empty() {
                // Categories: one label at the centre of each bar
                mesh.x_labels(n_bars * 2 + 1);
            }
            mesh.draw().map_err(|e| error(path, e))?;
            chart
                .draw_series(bars.iter().filter(|b| b.2 > 0).map(|&(a, b, n)| {
                    Rectangle::new([(a, $base), (b, n as f64)], BAR.filled())
                }))
                .map_err(|e| error(path, e))?;
            chart
                .draw_series(bars.iter().filter(|b| b.2 > 0).map(|&(a, b, n)| {
                    Rectangle::new([(a, $base), (b, n as f64)], WHITE.stroke_width(2))
                }))
                .map_err(|e| error(path, e))?;
        }};
    }

    match yscale {
        YScale::Lin => chart!(0.0..top * 1.05, 0.0),
        // Bars start just below 1, so a bin of one is still visible
        YScale::Log => chart!((0.5..top * 2.0).log_scale(), 0.5),
    }
    root.present().map_err(|e| error(path, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_png(path: &Path) -> bool {
        std::fs::read(path).map(|b| b.starts_with(b"\x89PNG\r\n\x1a\n")).unwrap_or(false)
    }

    #[test]
    fn draws_numeric_and_categorical_pngs() {
        let dir = std::env::temp_dir().join(format!("textogram-png-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let numeric_path = dir.join("numeric.png");
        numeric(&numeric_path, &[0.0, 1.0, 2.0], &[3, 0], YScale::Log, Some("T")).unwrap();
        assert!(is_png(&numeric_path));
        let single = dir.join("single.png");
        numeric(&single, &[5.0, 5.0], &[4], YScale::Lin, None).unwrap();
        assert!(is_png(&single));
        let cats = dir.join("cats.png");
        categories(&cats, &[("apple".into(), 2), ("pear".into(), 1)], YScale::Lin, None).unwrap();
        assert!(is_png(&cats));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
