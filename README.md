textogram
====

Text-based histograms. Pipe in numbers, one per line, and get a histogram in your terminal.

Example usage
----

How long are the commit titles in this repository?

    $ git log --format=%s | awk '{print length}' | textogram
     7.0 - 13.8 : ######################                               10% (5)
    13.8 - 20.6 : ###########################                          12% (6)
    20.6 - 27.4 : ##################################################   22% (11)
    27.4 - 34.2 : ##################################################   22% (11)
    34.2 - 41.0 : #############################################        20% (10)
    41.0 - 47.8 : ####                                                  2% (1)
    47.8 - 54.6 : #########                                             4% (2)
    54.6 - 61.4 : ####                                                  2% (1)
    61.4 - 68.2 : ####                                                  2% (1)
    68.2 - 75.0 : ####                                                  2% (1)

Focus on the meat of the distribution, with tidy bin edges. Values outside the range are counted on their own line.

    $ git log --format=%s | awk '{print length}' | textogram -a 0 -z 60 -n 12
     0 - 5  :                                                       0% (0)
     5 - 10 : ######                                                2% (1)
    10 - 15 : ###############################                      10% (5)
    15 - 20 : ###############################                      10% (5)
    20 - 25 : ##################################################   16% (8)
    25 - 30 : #####################################                12% (6)
    30 - 35 : ##################################################   16% (8)
    35 - 40 : ##################################################   16% (8)
    40 - 45 : ##################                                    6% (3)
    45 - 50 : ######                                                2% (1)
    50 - 55 : ######                                                2% (1)
    55 - 60 : ######                                                2% (1)
        >60 : 4% (2)

With a logarithmic scale, small bins are easier to see:

    $ git log --format=%s | awk '{print length}' | textogram -a 0 -z 60 -n 12 -y log
     0 - 5  :                                                       0% (0)
     5 - 10 : ############                                          2% (1)
    10 - 15 : #########################################            10% (5)
    ...

Count categories instead of binning numbers:

    $ git log --format=%ad --date=format:%a | textogram -c --title "Commits by weekday"
                          +--------------------+
                          | Commits by weekday |
                          +--------------------+
    Fri : #####################################                18% (9)
    Mon : #############################################        22% (11)
    Sat : #################################                    16% (8)
    Sun : ########                                              4% (2)
    Thu : ####################                                 10% (5)
    Tue : ##################################################   24% (12)
    Wed : ########                                              4% (2)

Options
----

| Option | |
|---|---|
| `-n`, `--num-bins N` | Number of equal-width bins (default 10) |
| `-a`, `--min X` / `-z`, `--max X` | Range of the bins; values outside it are counted on separate lines |
| `-b`, `--bins EDGE...` | Bin edges, instead of equal-width bins |
| `-c`, `--categorical` | Count each distinct line |
| `-y`, `--yscale lin\|log` | Bar length scale |
| `--height N` (or `--width N`) | Longest bar (default 50) |
| `-C`, `--char TEXT` | What bars are drawn with (default `#`) |
| `--title TEXT` | A boxed title above the histogram |
| `--no-counts` | Hide the percentage and count after each bar |
| `--png[=FILE]` | Also draw it as a PNG (default `out.png`) and open it |

Input is a file argument or standard input. Blank lines are ignored. Lines that aren't numbers (including `nan` and `inf`) are skipped, and the number skipped is reported on standard error.

Bins include their left edge and exclude their right one, except the last bin, which includes both, so the maximum is always counted. Labels show as many decimals as it takes to tell neighboring edges apart. Any bin with something in it gets at least one `#`.

Installation
----

With [Rust](https://rustup.rs) installed:

    $ cargo install --git https://github.com/adkein/textogram

That builds `--png` support in. For a smaller build without it:

    $ cargo install --git https://github.com/adkein/textogram --no-default-features

From a clone, `cargo test` runs the tests.
