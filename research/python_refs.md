# Open-license Python resources for advanced practitioners and AI agents

**The best freely available Python learning material for production work centers on roughly 20 open-licensed resources spanning architecture, typing, testing, packaging, and framework documentation.** The single highest-impact resource is *Cosmic Python* (Architecture Patterns with Python), which teaches DDD, TDD, and event-driven patterns with real Flask + SQLAlchemy + pytest code under a CC BY-NC-ND license. Combined with the official pytest, mypy, and Pydantic documentation (all MIT-licensed), a practitioner or coding agent can cover most decision-making bottlenecks in complex Python ecosystems without ever touching a paywalled book.

The landscape has a clear pattern: **framework and tool documentation is uniformly well-licensed** (MIT or BSD-3), while **book-length architecture and methodology guides are scarce and often carry NonCommercial restrictions**. The notable exception is Leonardo Giordani's *Clean Architectures in Python* under the permissive CC BY-SA 4.0. For packaging and tooling decisions, the Python Packaging User Guide (PSF License) and the newer Python Developer Tooling Handbook (free, license needs verification) together cover the modern PEP 621 / uv / Hatch era better than any single resource.

---

## Ranked top 20 with rationale

### 1. Architecture Patterns with Python ("Cosmic Python")
- **Author(s):** Harry Percival & Bob Gregory
- **Year / Updated:** 2020 / stable (last blog post Oct 2020)
- **Skill level:** Advanced
- **Focus:** Architecture (DDD, TDD, event-driven microservices, CQRS)
- **Value:** The definitive open resource for Python architecture. Implements Repository, Unit of Work, Service Layer, Domain Events, and Message Bus patterns with working code. Teaches dependency inversion without frameworks, structured test strategies per architectural layer, and the tradeoffs of each pattern. **Includes a companion code repo with runnable examples.**
- **License:** CC BY-NC-ND — [stated on cosmicpython.com](https://www.cosmicpython.com/)
- **Format:** HTML (free online) / AsciiDoc source on GitHub
- **URL:** https://www.cosmicpython.com/ | https://github.com/cosmicpython/book
- **Status:** Stable — book complete, code repo available
- **Limitations:** Uses Flask and SQLAlchemy 1.x (pre-2.0 API); no async patterns; ND license forbids derivative works; examples may be over-engineering for small projects

### 2. pytest documentation
- **Author(s):** Holger Krekel, Bruno Oliveira, Ronny Pfannschmidt et al.
- **Year / Updated:** 2004–present / actively maintained
- **Skill level:** Beginner to Advanced
- **Focus:** Testing strategy and framework
- **Value:** Comprehensive reference for the dominant Python testing framework. Deep coverage of **fixture scoping and dependency injection**, parametrization strategies, conftest layering, plugin development via hooks API, assertion introspection, and monkeypatching. The "How-to" guides cover real testing architecture decisions.
- **License:** MIT — [docs.pytest.org/en/stable/license.html](https://docs.pytest.org/en/stable/license.html)
- **Format:** HTML
- **URL:** https://docs.pytest.org/en/stable/
- **Status:** Active
- **Limitations:** Advanced plugin/hook patterns could use more examples; parametrize combinatorial explosion management is lightly documented

### 3. mypy documentation
- **Author(s):** Jukka Lehtosalo & mypy contributors (Python organization)
- **Year / Updated:** 2012–present / v1.19+ (Dec 2025)
- **Skill level:** Intermediate to Advanced
- **Focus:** Typing and static analysis
- **Value:** Authoritative reference for Python's most established type checker. Covers **protocols and structural subtyping**, advanced generics, TypeVar, ParamSpec, type narrowing, mypy daemon for large codebases, plugin development, and strict mode configuration. Essential for understanding how to add types to existing codebases.
- **License:** MIT — [github.com/python/mypy/blob/master/LICENSE](https://github.com/python/mypy/blob/master/LICENSE)
- **Format:** HTML (ReadTheDocs), PDF
- **URL:** https://mypy.readthedocs.io/en/stable/
- **Status:** Active
- **Limitations:** Can lag behind newest PEPs; some ParamSpec edge cases have sparse examples

### 4. Pydantic documentation
- **Author(s):** Samuel Colvin & Pydantic Services Inc.
- **Year / Updated:** 2017–present / v2.12+ (2026)
- **Skill level:** Intermediate to Advanced
- **Focus:** Typing, validation, and interface design
- **Value:** Goes far beyond basic validation. Covers **discriminated unions, generic models, custom validators (before/after/wrap), computed fields**, JSON Schema generation, and model composition. V2's Rust-powered core makes it production-critical. Teaches typing-driven design thinking.
- **License:** MIT — [github.com/pydantic/pydantic/blob/main/LICENSE](https://github.com/pydantic/pydantic/blob/main/LICENSE)
- **Format:** HTML (Material for MkDocs)
- **URL:** https://docs.pydantic.dev/latest/
- **Status:** Active — commercial backing, frequent releases
- **Limitations:** V1→V2 migration broke much existing code; some V1 patterns still surface in search results

### 5. Python Packaging User Guide
- **Author(s):** Python Packaging Authority (PyPA)
- **Year / Updated:** 2013–present / continuously maintained (2026)
- **Skill level:** Intermediate to Advanced
- **Focus:** Packaging, build, release, dependency management
- **Value:** The authoritative source for **PEP 621, PEP 517/518 standards**, pyproject.toml configuration, build backend selection, wheel/sdist formats, and PyPI publishing. Covers the complete packaging lifecycle. Regularly updated for new standards.
- **License:** PSF License v2 (text) + CC-BY-SA 3.0; code examples under Zero Clause BSD — [github.com/pypa/packaging.python.org/blob/main/README.rst](https://github.com/pypa/packaging.python.org/blob/main/README.rst)
- **Format:** HTML, Sphinx source on GitHub
- **URL:** https://packaging.python.org/
- **Status:** Active
- **Limitations:** Some legacy setup.py/setup.cfg pages coexist with modern pyproject.toml guidance; monorepo and CI/CD integration topics are thin

### 6. Clean Architectures in Python
- **Author(s):** Leonardo Giordani
- **Year / Updated:** 2nd edition 2020 (v2.1.1) / stable
- **Skill level:** Intermediate to Advanced
- **Focus:** Architecture (Clean Architecture, TDD)
- **Value:** Complete Clean Architecture walkthrough in Python — domain models, use cases, serializers, storage systems. **Most permissive license among architecture books (CC BY-SA 4.0)**. Free PDF on Leanpub (25,000+ downloads). Builds a real application layer by layer with tests at every step.
- **License:** CC BY-SA 4.0 — [github.com/pycabook/pycabook](https://github.com/pycabook/pycabook)
- **Format:** HTML (thedigitalcatbooks.com), PDF (Leanpub, $0 minimum), GitHub source
- **URL:** https://www.thedigitalcatbooks.com/pycabook-introduction/ | https://leanpub.com/clean-architectures-in-python
- **Status:** Stable — complete
- **Limitations:** Example app is relatively simple (rent system); first section on TDD basics may feel tangential for experienced developers; lighter on tradeoff discussion than Cosmic Python

### 7. FastAPI documentation
- **Author(s):** Sebastián Ramírez (tiangolo) & contributors
- **Year / Updated:** 2018–present / actively updated (2026)
- **Skill level:** Intermediate to Advanced
- **Focus:** Framework (API architecture, dependency injection, typing)
- **Value:** Among the best framework documentation in any ecosystem. Teaches **dependency injection, security/OAuth2 patterns, middleware architecture, background tasks**, WebSockets, and OpenAPI customization — all driven by Python type hints. The dependency injection system is an architecture pattern worth studying independently.
- **License:** MIT — [github.com/fastapi/fastapi/blob/master/LICENSE](https://github.com/fastapi/fastapi/blob/master/LICENSE)
- **Format:** HTML
- **URL:** https://fastapi.tiangolo.com/
- **Status:** Active — extremely active, large community
- **Limitations:** Advanced deployment/scaling topics are thin; the "Advanced User Guide" could go deeper on production patterns

### 8. Hypothesis documentation
- **Author(s):** David R. MacIver, Zac Hatfield-Dodds, & contributors
- **Year / Updated:** 2013–present / v6.151+ (2026)
- **Skill level:** Intermediate to Advanced
- **Focus:** Testing (property-based testing)
- **Value:** The gold standard for property-based testing in Python. Covers **stateful testing for complex state machines**, custom composite strategies, integration with typing (`from_type()`), settings profiles for CI, and the ghostwriter for auto-generating tests. Changes how you think about test design.
- **License:** MPL-2.0 — [github.com/HypothesisWorks/hypothesis](https://github.com/HypothesisWorks/hypothesis)
- **Format:** HTML (ReadTheDocs)
- **URL:** https://hypothesis.readthedocs.io/
- **Status:** Active — over a decade of development
- **Limitations:** Stateful testing docs are dense; designing good properties has a learning curve

### 9. SQLAlchemy documentation
- **Author(s):** Michael Bayer (zzzeek) & contributors
- **Year / Updated:** 2006–present / v2.0 actively maintained
- **Skill level:** Intermediate to Advanced
- **Focus:** Framework (database architecture, ORM patterns)
- **Value:** Unmatched depth on ORM internals — **identity map, unit of work, data mapper patterns**, relationship loading strategies, hybrid attributes, custom types, event system, and connection pooling. The v2.0 documentation distinguishes Core (SQL expression language) from ORM clearly.
- **License:** MIT — [github.com/sqlalchemy/sqlalchemy/blob/main/LICENSE](https://github.com/sqlalchemy/sqlalchemy/blob/main/LICENSE)
- **Format:** HTML, PDF
- **URL:** https://docs.sqlalchemy.org/en/20/
- **Status:** Active
- **Limitations:** 1.x→2.0 transition means much online content references old API; documentation is dense

### 10. Scientific Python Development Guide
- **Author(s):** Scientific Python community (Henry Schreiner et al.)
- **Year / Updated:** 2020 (Scikit-HEP) / 2023 (Scientific Python) / actively updated (2026)
- **Skill level:** Intermediate to Advanced
- **Focus:** Packaging, CI, testing, typing, code quality (cross-cutting)
- **Value:** The most opinionated and modern guide to Python project infrastructure. Covers **build backend selection across 9 backends** (hatchling, flit-core, PDM-backend, setuptools, scikit-build-core, meson-python, maturin), VCS versioning, CI configuration, sp-repo-review automated checks, and a companion cookiecutter template.
- **License:** BSD-3-Clause (code) / CC-BY (docs) — [scientific-python.org/about](https://scientific-python.org/about/)
- **Format:** HTML (MkDocs)
- **URL:** https://learn.scientific-python.org/development/
- **Status:** Active
- **Limitations:** Oriented toward scientific computing; some opinions (BSD license, src-layout) are ecosystem-specific

### 11. Test-Driven Development with Python, 3rd edition ("Obey the Testing Goat")
- **Author(s):** Harry J.W. Percival
- **Year / Updated:** 3rd edition 2025 (Python 3.14, Django 5)
- **Skill level:** Intermediate
- **Focus:** Testing methodology (TDD), architecture
- **Value:** Full TDD workflow demonstration with a real web app. The **"Hot Lava" chapter on test design tradeoffs** and the fast-tests vs. slow-tests architecture discussion are worth the read alone. Updated for modern Python.
- **License:** CC BY-NC-ND — [stated on every page of online book](https://www.obeythetestinggoat.com/book/preface.html)
- **Format:** HTML (free online)
- **URL:** https://www.obeythetestinggoat.com/
- **Status:** Active — 3rd edition just released
- **Limitations:** Django-centric; ND license restricts derivatives; some patterns specific to web development

### 12. Ruff documentation
- **Author(s):** Charlie Marsh & Astral
- **Year / Updated:** 2022–present / v0.15+ (2026)
- **Skill level:** Intermediate to Advanced
- **Focus:** Code quality, linting, formatting
- **Value:** Documentation for the tool that has effectively replaced Flake8, isort, Black, and many plugins. **800+ built-in rules** with per-rule documentation, typing-related linting (flake8-pyi rules), and configuration reference. Essential for understanding modern Python quality tooling.
- **License:** MIT — [github.com/astral-sh/ruff/blob/main/LICENSE](https://github.com/astral-sh/ruff/blob/main/LICENSE)
- **Format:** HTML (docs.astral.sh)
- **URL:** https://docs.astral.sh/ruff/
- **Status:** Active — backed by Astral, used by FastAPI, Pandas, SciPy
- **Limitations:** No plugin system (all rules in core); not all Pylint rules reimplemented

### 13. Python Developer Tooling Handbook
- **Author(s):** Tim Hopper
- **Year / Updated:** 2024–present / actively updated (2026)
- **Skill level:** Intermediate to Advanced
- **Focus:** Packaging, build tools, dependency management, tooling ecosystem
- **Value:** Explains the "why" behind tool choices — **uv vs Poetry vs pip, build backends compared**, linting tool landscape, virtual environments. Specifically addresses AI coding agent patterns, including modern project setup guides for AI assistants and Claude Code integration hooks. Extremely relevant to the stated use case.
- **License:** ⚠️ **Needs manual verification** — described as "free ebook," freely readable at pydevtools.com, companion repos on GitHub, but no explicit open-source license stated for content
- **Format:** HTML (pydevtools.com), companion GitHub repos
- **URL:** https://pydevtools.com/handbook/ | https://github.com/python-developer-tooling-handbook
- **Status:** Active — regularly updated with new content
- **Limitations:** Work in progress; license needs verification; may not qualify as "open license" in the strict sense

### 14. Pyright documentation
- **Author(s):** Microsoft (Eric Traut)
- **Year / Updated:** 2019–present / weekly releases (v1.1.400+)
- **Skill level:** Intermediate to Advanced
- **Focus:** Typing and static analysis
- **Value:** Best-in-class documentation on Python type system semantics. Covers **strict mode configuration, type completeness scoring**, advanced TypedDict patterns, overload matching rules, protocol semantics, and variance inference. Where mypy teaches usage, Pyright teaches understanding.
- **License:** MIT — confirmed via GitHub and npm registry
- **Format:** Markdown docs in GitHub repo (`/docs` folder)
- **URL:** https://github.com/microsoft/pyright/tree/main/docs
- **Status:** Active — extremely active, ~15k GitHub stars
- **Limitations:** Docs are Markdown files, not a polished documentation site; some behaviors differ from mypy

### 15. Python typing documentation (typing.readthedocs.io)
- **Author(s):** The Python Typing Team (PSF)
- **Year / Updated:** 2021–present / actively maintained
- **Skill level:** Intermediate to Advanced
- **Focus:** Type system specification
- **Value:** The authoritative specification for Python's type system. **Consolidates all typing PEPs** (generics, protocols, TypeVar, ParamSpec, TypeVarTuple) into a single reference. The definitive source when type checker docs disagree.
- **License:** PSF License v2; code examples under Zero-Clause BSD
- **Format:** HTML (ReadTheDocs)
- **URL:** https://typing.readthedocs.io/
- **Status:** Active
- **Limitations:** Specification-focused, not tutorial; assumes PEP familiarity

### 16. Hypermodern Python (blog series + cookiecutter)
- **Author(s):** Claudio Jolowicz
- **Year / Updated:** Blog 2020 / cookiecutter template actively maintained (uv-based variant 2024+)
- **Skill level:** Intermediate to Advanced
- **Focus:** Packaging, project infrastructure, CI/CD
- **Value:** End-to-end project infrastructure walkthrough demonstrating **integration of Poetry/uv, Nox, pytest, mypy, pre-commit, and Ruff**. The cookiecutter template provides an instantly usable production project skeleton.
- **License:** MIT (code/template) — [pypi.org/project/hypermodern-python/](https://pypi.org/project/hypermodern-python/); blog text license unspecified
- **Format:** HTML (blog), GitHub repo (cookiecutter)
- **URL:** https://blog.claudiojolowicz.com/posts/hypermodern-python-01-setup/ | https://github.com/cjolowicz/cookiecutter-hypermodern-python
- **Status:** Blog stable/archived; cookiecutter template active
- **Limitations:** Original blog uses Poetry (2020 era); some tooling recommendations now dated (flake8→Ruff). Not to be confused with the paid O'Reilly book "Hypermodern Python Tooling" (2024)

### 17. Hatch documentation
- **Author(s):** Ofek Lev & contributors (PyPA)
- **Year / Updated:** 2022–present / actively maintained
- **Skill level:** Intermediate to Advanced
- **Focus:** Packaging, build, project management
- **Value:** Covers the most modern PyPA-endorsed approach to project management. **Environment matrix system** (tox-like multi-version testing), plugin architecture, VCS-based versioning, custom build hooks, and hatchling build backend. Full PEP 517/621 compliance.
- **License:** MIT — [github.com/pypa/hatch](https://github.com/pypa/hatch)
- **Format:** HTML (Material for MkDocs)
- **URL:** https://hatch.pypa.io/
- **Status:** Active — Production/Stable
- **Limitations:** Smaller plugin ecosystem than Poetry; relatively newer tool

### 18. The Hitchhiker's Guide to Python
- **Author(s):** Kenneth Reitz, Tanya Schlusser, & 100+ contributors
- **Year / Updated:** 2011–present / stable (slow updates)
- **Skill level:** Intermediate
- **Focus:** Best practices (cross-cutting)
- **Value:** Opinionated, community-curated guide to doing Python right. The **project structuring, code quality, and packaging sections** remain useful references. Good for understanding ecosystem conventions.
- **License:** CC BY-NC-SA 3.0 — [docs.python-guide.org/notes/license/](https://docs.python-guide.org/notes/license/)
- **Format:** HTML (ReadTheDocs)
- **URL:** https://docs.python-guide.org/
- **Status:** Stable — low maintenance, largely dormant
- **Limitations:** Some sections reference Python 2 era; breadth over depth; NC license; some tooling recommendations are dated

### 19. Click documentation
- **Author(s):** Pallets Projects (Armin Ronacher) & contributors
- **Year / Updated:** 2014–present / v8.3+ (2025)
- **Skill level:** Intermediate to Advanced
- **Focus:** Automation/CLI development
- **Value:** The foundation for Python CLI architecture. Covers **composable command groups, custom parameter types, lazy subcommand loading, shell completion, and plugin architectures** via entry points. Underpins Flask's CLI and Typer.
- **License:** BSD-3-Clause — [click.palletsprojects.com/en/stable/license/](https://click.palletsprojects.com/en/stable/license/)
- **Format:** HTML
- **URL:** https://click.palletsprojects.com/en/stable/
- **Status:** Active — Production/Stable
- **Limitations:** No native type-hint support for parameter declaration (Typer fills this gap); advanced customization requires deep Click internals knowledge

### 20. Celery documentation
- **Author(s):** Ask Solem & contributors
- **Year / Updated:** 2009–present / v5.6+ (2026)
- **Skill level:** Intermediate to Advanced
- **Focus:** Async/concurrency (distributed task queue)
- **Value:** Essential for async task architecture at scale. Covers **canvas patterns (chains, groups, chords)**, task routing, periodic tasks, result backends, rate limiting, priority queues, and monitoring. Teaches distributed system design patterns.
- **License:** BSD-3-Clause (code) / CC BY-SA 4.0 (docs) — [github.com/celery/celery/blob/main/LICENSE](https://github.com/celery/celery/blob/main/LICENSE)
- **Format:** HTML (ReadTheDocs)
- **URL:** https://docs.celeryq.dev/
- **Status:** Active — community funded via Open Collective
- **Limitations:** No official Windows support; some advanced patterns under-documented; broker-specific quirks not always covered

---

## Coverage matrix across target categories

The matrix below shows how the top 20 resources map to the seven priority categories. ★★★ = primary focus, ★★ = substantial coverage, ★ = partial/secondary coverage.

| # | Resource | 1. Arch | 2. Typing | 3. Testing | 4. Packaging | 5. Async/Perf | 6. Automation | 7. Frameworks |
|---|---------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | Cosmic Python | ★★★ | ★ | ★★ | | | | ★ |
| 2 | pytest docs | | | ★★★ | | | | |
| 3 | mypy docs | | ★★★ | | | | | |
| 4 | Pydantic docs | | ★★★ | | | | | ★★ |
| 5 | PyPUG | | | | ★★★ | | | |
| 6 | Clean Arch Python | ★★★ | | ★★ | | | | |
| 7 | FastAPI docs | ★ | ★★ | | | ★ | | ★★★ |
| 8 | Hypothesis docs | | | ★★★ | | | | |
| 9 | SQLAlchemy docs | ★★ | | | | | | ★★★ |
| 10 | Sci Python Dev Guide | | ★ | ★ | ★★★ | | | |
| 11 | Testing Goat 3e | ★ | | ★★★ | | | | |
| 12 | Ruff docs | | ★ | | | | ★ | |
| 13 | PyDevTools Handbook | | | | ★★★ | | ★ | |
| 14 | Pyright docs | | ★★★ | | | | | |
| 15 | Typing docs | | ★★★ | | | | | |
| 16 | Hypermodern Python | | | ★ | ★★ | | ★ | |
| 17 | Hatch docs | | | | ★★★ | | | |
| 18 | Hitchhiker's Guide | ★ | | | ★ | | ★ | ★ |
| 19 | Click docs | | | | | | ★★★ | ★ |
| 20 | Celery docs | | | | | ★★ | | ★★★ |

**Category coverage assessment:** Architecture (3 strong resources), Typing (5 resources, well-covered), Testing (4 resources including property-based), Packaging (5 resources, excellent coverage), Async/Performance (2 resources — the weakest category, since the best books like *High Performance Python* are proprietary), Automation (3 resources), Frameworks (5 resources). The async/performance gap is partially filled by Python's official asyncio and concurrent.futures documentation (PSF License v2, actively maintained at docs.python.org).

---

## Starter stack: 8 resources in recommended reading order

The sequence below is designed for **maximum practical impact** — each resource builds on concepts from earlier ones, progressing from architecture thinking to implementation skill to project infrastructure.

1. **Cosmic Python** → Establishes the mental framework for structuring Python applications. Read the first 6 chapters (through Service Layer) before anything else. This changes how you think about code organization.

2. **pytest documentation** → With architecture patterns in mind, learn the testing infrastructure. Focus on fixtures, parametrize, conftest patterns, and the "How-to" guides. Skip the basic tutorial if you already use pytest.

3. **mypy documentation** → Read the "Getting started" section, then jump to Protocols, Generics, and the "Common issues and solutions" page. This is where typing becomes a design tool rather than annotation busywork.

4. **Pydantic documentation** → Read the Concepts section, focusing on validators, generic models, and discriminated unions. Pydantic is where typing meets runtime validation, and understanding it deeply changes how you design data interfaces.

5. **Python Packaging User Guide** → Read the "Tutorials" section end-to-end, then the "Guides" on pyproject.toml and dependency specification. This prevents the packaging mistakes that plague most Python projects.

6. **FastAPI documentation** → Read the Tutorial–User Guide through "Dependencies" (the first ~20 sections). FastAPI's dependency injection system is an architecture pattern worth internalizing independently of whether you build APIs.

7. **Hypothesis documentation** → Read "Quick start" then jump to "Details and advanced features." Property-based testing fundamentally changes test design. The `from_type()` integration with typing is particularly powerful.

8. **Scientific Python Development Guide** → Read last as a capstone. It synthesizes packaging, CI, typing, and testing into a cohesive project setup philosophy. Use the companion `sp-repo-review` to audit your projects against its recommendations.

---

## Rejected candidates with reasons

| Resource | Reason for rejection |
|----------|---------------------|
| **Fluent Python** (Luciano Ramalho, O'Reilly) | Proprietary license. Excellent book but not open-access. No CC or free-to-read version exists. |
| **Effective Python** (Brett Slatkin, Addison-Wesley) | Proprietary license. Not available under any open license. |
| **Python Cookbook** (Beazley & Jones, O'Reilly) | Proprietary license. Code samples on GitHub but book text is copyrighted. |
| **CPython Internals** (Anthony Shaw, Real Python) | Proprietary/paid (~$40 digital). Extremely valuable for performance understanding but not open. DRM-free but licensed for personal use only. |
| **High Performance Python** (Gorelick & Ozsvald, O'Reilly) | Proprietary license. No open version. Leaves a gap in the async/performance category. |
| **Robust Python** (Patrick Viafore, O'Reilly) | Proprietary license. Covers typing-driven development but not open-access. |
| **Python Testing with pytest** (Brian Okken, Pragmatic Programmers) | Proprietary license. No CC or open version. |
| **faif/python-patterns** (GitHub, 42.6k stars) | **No license file.** Open issue #143 since May 2016 explicitly notes the missing LICENSE. Under default copyright, all rights reserved despite being public. Cannot recommend for reuse. |
| **Python 3 Patterns, Recipes and Idioms** (Bruce Eckel) | CC BY-SA 3.0 but **extremely outdated** (frozen ~2017), many sections incomplete, no modern Python features (dataclasses, type hints, async, match). |
| **The Little Book of Python Anti-Patterns** (QuantifiedCode) | CC BY-NC-SA 4.0 but **unmaintained since ~2018**. Company defunct. Some patterns reference Python 2 idioms. No coverage of 3.10+ features. Still accessible at quantifiedcode.github.io but effectively abandoned. |
| **Full Stack Python** (Matt Makai) | MIT license but **dormant since ~2021**. Content increasingly outdated. More of a curated link directory than an instructional resource. |
| **MutPy** (mutation testing) | Apache 2.0 but **stale** — last significant updates ~2019. Superseded by mutmut for active development. |
| **Automate the Boring Stuff** (Al Sweigart) | CC BY-NC-SA 3.0 — open license. Rejected because **too beginner-oriented** for the target audience. Part 2 automation patterns are useful but the overall signal-to-noise ratio for advanced practitioners is low. |
| **Python for DevOps** (Noah Gift et al., O'Reilly) | **Book text is proprietary.** Only the companion code repo (paiml/python_devops_book) is open. Not a standalone learning resource. |
| **Event Sourced Building Blocks for DDD** (John Bywater) | **License unclear, book incomplete.** Available on Leanpub but no CC/open license confirmed. Described as "not quite finished." |
| **Invoke documentation** | BSD-2-Clause — open license. Rejected as **too narrow** for a top-20 slot and development has slowed significantly. Useful reference but not high-impact enough. |

---

## Acquisition plan for offline use

Priority tiers for local mirroring, based on value density and format suitability.

### P0 — Mirror immediately (highest value, most self-contained)

| Resource | Method | Size estimate |
|----------|--------|---------------|
| **Cosmic Python** | `git clone https://github.com/cosmicpython/book` (AsciiDoc source) + `wget -r cosmicpython.com` for HTML | ~5 MB source, ~15 MB rendered |
| **Python Packaging User Guide** | `git clone https://github.com/pypa/packaging.python.org` (Sphinx source) | ~20 MB with build artifacts |
| **pytest documentation** | `pip install pytest` includes docs; or Sphinx source from GitHub | ~10 MB |
| **mypy documentation** | `git clone https://github.com/python/mypy` (`/docs` directory) | ~5 MB docs only |
| **Clean Architectures in Python** | PDF from Leanpub ($0) + `git clone https://github.com/pycabook/pycabook` | ~3 MB PDF, ~2 MB source |

### P1 — Mirror soon (high value, active use expected)

| Resource | Method | Notes |
|----------|--------|-------|
| **Scientific Python Dev Guide** | `git clone https://github.com/scientific-python/cookie` (includes guide) | MkDocs source |
| **Hypothesis docs** | Sphinx source from HypothesisWorks/hypothesis `/docs` | ~3 MB |
| **Hypermodern Python cookiecutter** | `git clone https://github.com/cjolowicz/cookiecutter-hypermodern-python` | Template + blog posts |
| **Pydantic docs** | `git clone https://github.com/pydantic/pydantic` (`/docs` directory) | ~15 MB |
| **Ruff docs** | `git clone https://github.com/astral-sh/ruff` (`/docs` directory) | ~10 MB |
| **Python Typing docs** | Sphinx source from python/typing | ~2 MB |

### P2 — Mirror as needed (large, useful as reference)

| Resource | Method | Notes |
|----------|--------|-------|
| **FastAPI docs** | Full site mirror or GitHub source; large due to examples | ~50 MB+ |
| **SQLAlchemy docs** | Available as PDF at docs.sqlalchemy.org; very large | ~30 MB |
| **Hatch docs** | GitHub source, MkDocs | ~5 MB |
| **Click docs** | Sphinx source from Pallets GitHub | ~5 MB |
| **Celery docs** | Sphinx source from celery/celery `/docs` | ~10 MB |
| **Hitchhiker's Guide** | `git clone https://github.com/realpython/python-guide` | ~10 MB |
| **Obey the Testing Goat** | `wget -r obeythetestinggoat.com` (HTML only, no PDF) | ~20 MB |
| **Pyright docs** | Markdown files in `microsoft/pyright/docs` | ~2 MB |
| **Python Developer Tooling Handbook** | Mirror pydevtools.com (license status needs confirmation first) | ~15 MB est. |

**Offline build recommendation:** For P0 and P1 resources with Sphinx/MkDocs sources, build HTML locally with `sphinx-build` or `mkdocs build` to ensure complete, interlinked documentation. Store Git repos rather than HTML snapshots to enable version tracking and updates via `git pull`.

---

## What this stack does not cover well

Three gaps persist that have no high-quality open-license solution:

- **CPython performance internals and profiling strategy** — Anthony Shaw's book and *High Performance Python* are both proprietary. The official `cProfile` and `tracemalloc` docs (PSF License) cover the tools but not the strategy. Third-party profilers (py-spy, Scalene, memray) have MIT-licensed docs that partially fill this gap.
- **Advanced async architecture patterns** — The official asyncio docs cover APIs but not production architecture (structured concurrency design, error propagation strategies, backpressure patterns). No comprehensive open resource exists for this.
- **Large-scale refactoring methodology** — No open Python-specific resource covers refactoring patterns systematically. The rejected Eckel book attempted this but is fatally outdated.