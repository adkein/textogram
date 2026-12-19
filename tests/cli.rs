//! Runs the textogram binary on small inputs, including each bug the Python version had.

use std::io::Write;
use std::process::{Command, Output, Stdio};

fn run(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_textogram"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

fn stdout(args: &[&str], input: &str) -> String {
    let out = run(args, input);
    assert!(out.status.success(), "failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

fn counts(output: &str) -> u64 {
    output.lines().filter_map(|l| l.rsplit_once('(')?.1.strip_suffix(')')?.parse::<u64>().ok()).sum()
}

#[test]
fn every_value_is_counted_including_the_maximum() {
    let out = stdout(&[], "0.9\n0.1\n0.2\n0.23\n0.24\n0.8\n0.9\n");
    assert_eq!(counts(&out), 7);
    assert!(out.lines().last().unwrap().ends_with("29% (2)"), "{out}");
}

#[test]
fn many_values_at_the_maximum_are_not_lost() {
    let input = format!("1\n{}", "5\n".repeat(500));
    let out = stdout(&["-n", "2"], &input);
    assert_eq!(out, "1 - 3 : #                                                    <1% (1)\n3 - 5 : ##################################################  100% (500)\n");
}

#[test]
fn a_left_tail_does_not_shift_the_labels() {
    let out = stdout(&["-a", "3", "-n", "4"], &(1..=10).map(|i| format!("{i}\n")).collect::<String>());
    let labels: Vec<&str> = out.lines().map(|l| l.split(" : ").next().unwrap().trim()).collect();
    assert_eq!(labels, vec!["<3.00", "3.00 - 4.75", "4.75 - 6.50", "6.50 - 8.25", "8.25 - 10.00"]);
    assert_eq!(counts(&out), 10);
}

#[test]
fn categories_need_no_extra_flag() {
    let out = stdout(&["-c"], "pear\napple\npear\n");
    assert_eq!(out, "apple : #########################                            33% (1)\n pear : ##################################################   67% (2)\n");
}

#[test]
fn the_old_everything_and_with_counts_flags_are_accepted() {
    assert_eq!(stdout(&["-c", "-e"], "a\n"), stdout(&["-c"], "a\n"));
    assert_eq!(stdout(&["--with-counts"], "1\n2\n"), stdout(&[], "1\n2\n"));
}

#[test]
fn no_counts_hides_them() {
    assert_eq!(stdout(&["-n", "2", "--no-counts", "--height", "4"], "1\n2\n2\n"), "1.0 - 1.5 : ##\n1.5 - 2.0 : ####\n");
}

#[test]
fn identical_values_make_one_bar() {
    assert_eq!(stdout(&["--height", "3"], "5\n5\n5\n"), "5 - 5 : ###  100% (3)\n");
}

#[test]
fn custom_bins_apply_to_identical_values() {
    assert_eq!(counts(&stdout(&["-b", "0", "5", "10"], "5\n5\n5\n")), 3);
}

#[test]
fn negative_numbers_work_as_option_values() {
    let out = stdout(&["-a", "-10", "-z", "10", "-n", "2", "--no-counts", "--height", "2"], "-5\n5\n");
    assert_eq!(out, "-10 - 0   : ##\n  0 - 10  : ##\n");
}

#[test]
fn skipped_lines_are_reported_on_stderr() {
    let out = run(&[], "1\nnan\ninf\nword\n2\n");
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stderr), "textogram: skipped 3 lines that aren't numbers\n");
    assert_eq!(counts(&String::from_utf8_lossy(&out.stdout)), 2);
}

#[test]
fn bad_input_is_an_error() {
    for (args, input, message) in [
        (vec!["-a", "8", "-z", "2"], "1\n9\n", "the range is empty"),
        (vec!["-b", "0", "5", "3"], "1\n", "strictly increasing"),
        (vec![], "word\n", "no numbers found"),
        (vec!["-c"], "\n\n", "no data"),
        (vec!["--height", "0"], "1\n", "--height must be at least 1"),
    ] {
        let out = run(&args, input);
        assert!(!out.status.success(), "{args:?} should fail");
        assert!(String::from_utf8_lossy(&out.stderr).contains(message), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn reads_a_file_argument() {
    let path = std::env::temp_dir().join(format!("textogram-cli-{}.txt", std::process::id()));
    std::fs::write(&path, "1\n2\n").unwrap();
    assert_eq!(stdout(&[path.to_str().unwrap()], ""), stdout(&[], "1\n2\n"));
    std::fs::remove_file(path).unwrap();
}
