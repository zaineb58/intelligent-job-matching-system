# Demo data

`data/jobs.csv` contains six fictional job examples created for this repository.
They are deliberately labeled illustrative and are not scraped or copied from
employer postings. The comma-separated columns store normalized job identifiers,
titles, descriptions, JSON arrays of required/optional skills, experience level,
location, and job category.

`data/relevance_labels.csv` contains three short synthetic candidate profiles
and manually assigned binary relevance judgments for each sample job. These
labels are demonstration judgments, not expert or hiring-outcome labels. The
small set is useful for exercising metric code but is too small and artificial
to support broad conclusions about ranking quality.

No external job-description data is included. When replacing the examples,
obtain job data from a source whose license and terms permit this use, preserve
attribution where required, and document its provenance.
