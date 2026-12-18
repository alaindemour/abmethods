# Build Reveal.js slide decks from slide-annotated notebooks.
#
#   make slides   build every slides/<name>.ipynb into build/slides/<name>.html
#   make html     render every notebooks/<name>.ipynb into build/html/<name>.html
#   make all      both of the above, plus build/index.html linking everything
#   make reference  snapshot the current decks as the comparison baseline (build/reference)
#   make check    rebuild decks and compare their structure against build/reference
#   make clean    remove built output (keeps build/reference)
#
# Notebooks are executed on every build because nbstripout strips outputs on
# git operations; see scripts/build_deck.py for details.

DECKS     := $(notdir $(basename $(wildcard slides/*.ipynb)))
SLIDES    := $(patsubst %,build/slides/%.html,$(DECKS))
NOTEBOOKS := $(notdir $(basename $(wildcard notebooks/*.ipynb)))
HTML      := $(patsubst %,build/html/%.html,$(NOTEBOOKS))

.PHONY: all slides html reference check clean

all: slides html build/index.html

build/index.html: $(SLIDES) $(HTML) scripts/build_index.py
	python3 scripts/build_index.py build

slides: $(SLIDES)

html: $(HTML)

build/html/%.html: notebooks/%.ipynb
	jupyter nbconvert --to html --execute --ExecutePreprocessor.timeout=600 --output-dir build/html $<

build/slides/%.html: slides/%.ipynb scripts/build_deck.py
	python3 scripts/build_deck.py $< $@

reference: slides
	@mkdir -p build/reference
	@for d in $(DECKS); do \
	  cp build/slides/$$d.html build/reference/$$d.html; \
	  python3 scripts/deck_report.py build/slides/$$d.html > build/reference/$$d.txt; \
	  echo "snapshot $$d"; \
	done

check: slides
	@for d in $(DECKS); do \
	  if python3 scripts/deck_report.py build/slides/$$d.html | diff build/reference/$$d.txt - ; \
	  then echo "OK   $$d"; else echo "DIFF $$d"; fi; \
	done

clean:
	rm -rf build/slides build/html build/index.html
