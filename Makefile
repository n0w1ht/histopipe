info: histopipe.info dir

histopipe.info: histopipe.texi
	makeinfo --no-split $<

dir: histopipe.info
	rm -f dir
	install-info --info-dir=. $<

.PHONY: info
