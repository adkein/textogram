//! Text-based histograms of numbers or categories, read one per line.

use std::collections::HashMap;

#[cfg(feature = "png")]
pub mod png;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YScale {
    Lin,
    Log,
}

/// How a histogram is drawn as text.
#[derive(Clone, Debug)]
pub struct Style {
    pub width: usize,
    pub bar: String,
    pub counts: bool,
    pub yscale: YScale,
    pub title: Option<String>,
}

/// Numbers parsed from input, and how many non-empty lines weren't finite numbers.
#[derive(Debug, Default, PartialEq)]
pub struct Numbers {
    pub values: Vec<f64>,
    pub skipped: usize,
}

fn lines(input: &[u8]) -> impl Iterator<Item = &[u8]> {
    input.split(|&b| b == b'\n').map(|line| line.trim_ascii()).filter(|line| !line.is_empty())
}

/// Parses one number per line. Blank lines are ignored; lines that aren't finite numbers
/// (words, `nan`, `inf`) are counted in `skipped`.
pub fn parse_numbers(input: &[u8]) -> Numbers {
    let mut numbers = Numbers::default();
    for line in lines(input) {
        match std::str::from_utf8(line).ok().and_then(|s| s.parse::<f64>().ok()) {
            Some(v) if v.is_finite() => numbers.values.push(v),
            _ => numbers.skipped += 1,
        }
    }
    numbers
}

/// Counts each distinct non-empty line, sorted by the line's text.
pub fn count_categories(input: &[u8]) -> Vec<(String, u64)> {
    let mut counts: HashMap<&[u8], u64> = HashMap::new();
    for line in lines(input) {
        *counts.entry(line).or_insert(0) += 1;
    }
    let mut categories: Vec<(String, u64)> =
        counts.into_iter().map(|(k, n)| (String::from_utf8_lossy(k).into_owned(), n)).collect();
    categories.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    categories
}

/// How the numeric bins are chosen.
#[derive(Clone, Debug, Default)]
pub struct Binning {
    pub edges: Option<Vec<f64>>,
    pub num_bins: usize,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

/// Bin edges, from explicit edges or from `num_bins` equal bins over min..max.
pub fn bin_edges(values: &[f64], binning: &Binning) -> Result<Vec<f64>, String> {
    if let Some(edges) = &binning.edges {
        if edges.len() < 2 {
            return Err("--bins needs at least two edges".into());
        }
        if edges.iter().any(|e| !e.is_finite()) || edges.windows(2).any(|w| w[0] >= w[1]) {
            return Err("--bins edges must be finite and strictly increasing".into());
        }
        return Ok(edges.clone());
    }
    if binning.num_bins == 0 {
        return Err("--num-bins must be at least 1".into());
    }
    let data_min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let data_max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = binning.min.unwrap_or(data_min);
    let hi = binning.max.unwrap_or(data_max);
    if !lo.is_finite() || !hi.is_finite() {
        return Err("no numbers to bin".into());
    }
    if lo == hi && binning.min.is_none() && binning.max.is_none() {
        // Every value is the same: one bin holding all of them
        return Ok(vec![lo, hi]);
    }
    if lo >= hi {
        return Err(format!("the range is empty: min {lo} is not below max {hi}"));
    }
    let n = binning.num_bins;
    let step = (hi - lo) / n as f64;
    let mut edges: Vec<f64> = (0..n).map(|i| lo + step * i as f64).collect();
    // Exactly hi, not lo + n*step, so rounding can't push the maximum outside the last bin
    edges.push(hi);
    Ok(edges)
}

/// Counts per bin, plus values below the first edge and above the last.
#[derive(Debug, PartialEq)]
pub struct BinCounts {
    pub counts: Vec<u64>,
    pub below: u64,
    pub above: u64,
}

/// Bins are half-open, [left, right), except the last, which includes its right edge.
pub fn count_bins(values: &[f64], edges: &[f64]) -> BinCounts {
    let n = edges.len() - 1;
    let (first, last) = (edges[0], edges[n]);
    let inner = &edges[1..n];
    let mut counts = vec![0u64; n];
    let (mut below, mut above) = (0, 0);
    for &v in values {
        if v < first {
            below += 1;
        } else if v > last {
            above += 1;
        } else {
            counts[inner.partition_point(|&e| e <= v)] += 1;
        }
    }
    BinCounts { counts, below, above }
}

/// The fewest decimals (up to 12) that show every edge to within 1% of the narrowest bin,
/// so neighboring labels never collapse into the same number.
pub fn decimals(edges: &[f64]) -> usize {
    let min_step = edges.windows(2).map(|w| w[1] - w[0]).filter(|&d| d > 0.0).fold(f64::INFINITY, f64::min);
    let tolerance = if min_step.is_finite() { min_step * 0.01 } else { 0.0 };
    (0..=12)
        .find(|&p| {
            edges.iter().all(|&e| {
                let shown: f64 = format!("{e:.p$}").parse().unwrap_or(f64::NAN);
                (shown - e).abs() <= tolerance + e.abs() * 1e-12
            })
        })
        .unwrap_or(12)
}

/// One line of output.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub label: String,
    pub count: u64,
    /// Tails (values outside the bins) are listed with their count but no bar.
    pub tail: bool,
}

/// Rows for numeric bins: `lo - hi` labels, with `<lo` and `>hi` rows for values outside.
pub fn numeric_rows(edges: &[f64], counts: &BinCounts) -> Vec<Row> {
    let p = decimals(edges);
    let shown: Vec<String> = edges.iter().map(|e| format!("{e:.p$}")).collect();
    let w = shown.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut rows = Vec::with_capacity(counts.counts.len() + 2);
    if counts.below > 0 {
        rows.push(Row { label: format!("<{}", shown[0]), count: counts.below, tail: true });
    }
    for (i, &count) in counts.counts.iter().enumerate() {
        rows.push(Row { label: format!("{:>w$} - {:<w$}", shown[i], shown[i + 1]), count, tail: false });
    }
    if counts.above > 0 {
        rows.push(Row { label: format!(">{}", shown[shown.len() - 1]), count: counts.above, tail: true });
    }
    rows
}

pub fn category_rows(categories: &[(String, u64)]) -> Vec<Row> {
    categories.iter().map(|(name, count)| Row { label: name.clone(), count: *count, tail: false }).collect()
}

fn percentage(count: u64, total: u64) -> String {
    if count == 0 || total == 0 {
        return "0%".into();
    }
    let pct = (100.0 * count as f64 / total as f64).round();
    if pct == 0.0 {
        "<1%".into()
    } else {
        format!("{pct}%")
    }
}

fn scaled(count: u64, yscale: YScale) -> f64 {
    match (yscale, count) {
        (_, 0) => 0.0,
        (YScale::Lin, n) => n as f64,
        // log2 + 1, so a bin of one still gets a bar
        (YScale::Log, n) => (n as f64).log2() + 1.0,
    }
}

/// Draws the rows as text. `total` is the count percentages are taken of.
pub fn render(rows: &[Row], total: u64, style: &Style) -> String {
    let label_width = rows.iter().map(|r| r.label.chars().count()).max().unwrap_or(0);
    let bar_unit = style.bar.chars().count().max(1);
    let top = rows.iter().filter(|r| !r.tail).map(|r| scaled(r.count, style.yscale)).fold(0.0, f64::max);

    let mut lines = Vec::with_capacity(rows.len());
    for row in rows {
        let label = format!("{:>label_width$}", row.label);
        if row.tail {
            lines.push(format!("{label} : {} ({})", percentage(row.count, total), row.count));
            continue;
        }
        let value = scaled(row.count, style.yscale);
        let mut length = if top > 0.0 { (style.width as f64 * value / top) as usize } else { 0 };
        if row.count > 0 {
            // Anything nonzero gets at least one character, so it can't be mistaken for empty
            length = length.max(1);
        }
        let mut line = format!("{label} : {}", style.bar.repeat(length));
        if style.counts {
            line.push_str(&" ".repeat((style.width - length) * bar_unit));
            line.push_str(&format!("  {:>4} ({})", percentage(row.count, total), row.count));
        }
        lines.push(line);
    }

    let mut out = String::new();
    if let Some(title) = style.title.as_deref().filter(|t| !t.is_empty()) {
        let inner = title.chars().count() + 2;
        let histogram_width = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
        let indent = " ".repeat(histogram_width.saturating_sub(inner + 2) / 2);
        out.push_str(&format!("{indent}+{}+\n{indent}| {title} |\n{indent}+{}+\n", "-".repeat(inner), "-".repeat(inner)));
    }
    for line in lines {
        out.push_str(&line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn style() -> Style {
        Style { width: 10, bar: "#".into(), counts: true, yscale: YScale::Lin, title: None }
    }

    fn binning(num_bins: usize) -> Binning {
        Binning { num_bins, ..Default::default() }
    }

    #[test]
    fn parses_numbers_and_counts_what_it_skips() {
        let n = parse_numbers(b" 1\n2.5\r\n\nabc\nnan\ninf\n-3e2\n");
        assert_eq!(n.values, vec![1.0, 2.5, -300.0]);
        assert_eq!(n.skipped, 3);
    }

    #[test]
    fn the_maximum_lands_in_the_last_bin() {
        let values = [0.9, 0.1, 0.2, 0.23, 0.24, 0.8, 0.9];
        let edges = bin_edges(&values, &binning(10)).unwrap();
        let c = count_bins(&values, &edges);
        assert_eq!(c.counts.iter().sum::<u64>(), 7);
        assert_eq!(c.counts[9], 2);
    }

    #[test]
    fn rounding_cannot_push_the_maximum_out() {
        let values = [0.1, 0.3, 0.7];
        let edges = bin_edges(&values, &binning(3)).unwrap();
        assert_eq!(*edges.last().unwrap(), 0.7);
        assert_eq!(count_bins(&values, &edges).counts, vec![1, 1, 1]);
    }

    #[test]
    fn values_on_an_inner_edge_go_right() {
        assert_eq!(count_bins(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]).counts, vec![1, 2]);
    }

    #[test]
    fn tails_are_counted_and_labelled_apart_from_the_bins() {
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        let b = Binning { num_bins: 4, min: Some(3.0), ..Default::default() };
        let edges = bin_edges(&values, &b).unwrap();
        let c = count_bins(&values, &edges);
        assert_eq!((c.below, c.counts.clone(), c.above), (2, vec![2, 2, 2, 2], 0));
        let labels: Vec<String> = numeric_rows(&edges, &c).into_iter().map(|r| r.label).collect();
        assert_eq!(labels, vec!["<3.00", " 3.00 - 4.75 ", " 4.75 - 6.50 ", " 6.50 - 8.25 ", " 8.25 - 10.00"]);
    }

    #[test]
    fn decimals_keep_neighbouring_edges_apart() {
        assert_eq!(decimals(&[0.0, 10.0, 20.0]), 0);
        assert_eq!(decimals(&[3.0, 4.75, 6.5]), 2);
        assert_eq!(decimals(&[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]), 2);
        assert_eq!(decimals(&[5.0, 5.0]), 0);
        assert_eq!(decimals(&[0.1, 0.1]), 1);
    }

    #[test]
    fn identical_values_make_one_bin() {
        let edges = bin_edges(&[5.0, 5.0], &binning(10)).unwrap();
        assert_eq!(edges, vec![5.0, 5.0]);
        assert_eq!(count_bins(&[5.0, 5.0], &edges).counts, vec![2]);
    }

    #[test]
    fn custom_edges_are_used_even_for_identical_values() {
        let b = Binning { edges: Some(vec![0.0, 5.0, 10.0]), ..Default::default() };
        let edges = bin_edges(&[5.0, 5.0, 5.0], &b).unwrap();
        assert_eq!(count_bins(&[5.0, 5.0, 5.0], &edges).counts, vec![0, 3]);
    }

    #[test]
    fn bad_ranges_and_edges_are_errors() {
        let b = Binning { num_bins: 2, min: Some(8.0), max: Some(2.0), ..Default::default() };
        assert!(bin_edges(&[1.0, 9.0], &b).is_err());
        let b = Binning { edges: Some(vec![0.0, 5.0, 3.0]), ..Default::default() };
        assert!(bin_edges(&[1.0], &b).is_err());
        assert!(bin_edges(&[1.0, 2.0], &binning(0)).is_err());
        assert!(bin_edges(&[], &binning(10)).is_err());
    }

    #[test]
    fn small_bins_still_get_a_bar_and_a_percentage() {
        let rows = vec![
            Row { label: "a".into(), count: 1, tail: false },
            Row { label: "b".into(), count: 500, tail: false },
            Row { label: "c".into(), count: 0, tail: false },
        ];
        let out = render(&rows, 501, &style());
        assert_eq!(out, "a : #            <1% (1)\nb : ##########  100% (500)\nc :               0% (0)\n");
    }

    #[test]
    fn without_counts_lines_have_no_trailing_spaces() {
        let rows = vec![Row { label: "a".into(), count: 1, tail: false }, Row { label: "b".into(), count: 2, tail: false }];
        let out = render(&rows, 3, &Style { counts: false, ..style() });
        assert_eq!(out, "a : #####\nb : ##########\n");
    }

    #[test]
    fn multi_character_bars_stay_aligned() {
        let rows = vec![Row { label: "a".into(), count: 1, tail: false }, Row { label: "b".into(), count: 2, tail: false }];
        let out = render(&rows, 3, &Style { width: 2, bar: "<>".into(), ..style() });
        assert_eq!(out, "a : <>     33% (1)\nb : <><>   67% (2)\n");
    }

    #[test]
    fn log_scale() {
        let rows = vec![Row { label: "a".into(), count: 1, tail: false }, Row { label: "b".into(), count: 8, tail: false }];
        let out = render(&rows, 9, &Style { counts: false, yscale: YScale::Log, ..style() });
        assert_eq!(out, "a : ##\nb : ##########\n");
    }

    #[test]
    fn categories_are_counted_and_sorted() {
        let cats = count_categories(b"pear\napple\n\npear\n apple \nfig\n");
        assert_eq!(cats, vec![("apple".into(), 2), ("fig".into(), 1), ("pear".into(), 2)]);
    }

    #[test]
    fn title_is_boxed_and_centred() {
        let rows = vec![Row { label: "a".into(), count: 1, tail: false }];
        let out = render(&rows, 1, &Style { counts: false, title: Some("Hi".into()), ..style() });
        assert_eq!(out, "    +----+\n    | Hi |\n    +----+\na : ##########\n");
    }
}
