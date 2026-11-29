## Report

The report is available in the REPORT.md file

## How to run

### Sync the dependencies

```bash
uv sync --extra dev
```

### Configure and run pre-commit

```bash
uv run prek install
uv run prek run --all-files
```

### Run the project

```bash
uv run part1 # or part2
```

### Generate the PDF report

```bash
uv run pandoc REPORT.md -o SN_L5_Kowalski_Mateusz.pdf --pdf-engine=weasyprint -V geometry:margin=2.5cm -V fontsize=11pt -V lang=pl-PL
```
