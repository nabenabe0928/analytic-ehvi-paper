file_name="main"
mkdir out/
pdflatex ${file_name}.tex
pbibtex ${file_name}
pdflatex ${file_name}.tex
pdflatex ${file_name}.tex
mv ${file_name}.* out/
mv out/${file_name}.tex .
