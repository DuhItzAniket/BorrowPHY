.PHONY: figures pdf clean

figures:
	mkdir -p figures
	rsvg-convert -f pdf -o figures/three_way_speedup.pdf ../docs/results/three_way_speedup_print.svg
	rsvg-convert -f pdf -o figures/latency_p50_p999.pdf ../docs/results/latency_p50_p999_print.svg
	rsvg-convert -f pdf -o figures/fp16_vs_tf32_speedup.pdf ../docs/results/fp16_vs_tf32_speedup_print.svg
	rsvg-convert -f pdf -o figures/cdlc_ldpc_bler.pdf ../docs/results/cdlc_ldpc_bler_print.svg

pdf: figures
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex
	cp main.pdf BorrowPHY_Paper.pdf

clean:
	rm -f *.aux *.bbl *.blg *.log *.out main.pdf *.toc *.fls *.fdb_latexmk
