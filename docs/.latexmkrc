use File::Path qw(make_path);

$pdf_mode = 5;        # xelatex (needed for the Times New Roman system font)
$out_dir = 'build';   # all aux files and the PDF go here
$bibtex_use = 1.5;

$xelatex  = 'xelatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$pdflatex = $xelatex;

make_path("$out_dir/chapters");

# \includepdf drops the values typed into the form fields of title.pdf, so the thesis includes a
# flattened copy instead. The script skips the work while the copy is newer than title.pdf.
system('python3', 'scripts/flatten_title.py', 'title.pdf', "$out_dir/title_flat.pdf") == 0
  or die "latexmk: could not flatten title.pdf (see the message above)\n";
