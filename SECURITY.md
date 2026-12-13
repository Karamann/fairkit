# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Security & Privacy Model

`fairkit` is designed as a **local-first, zero-telemetry** toolkit:

- No network calls are made during auditing or report generation.
- Exported HTML dashboards (`audit_report.html`) are 100% standalone and escape all user-supplied strings (`html.escape`) to prevent XSS when viewing untrusted model or subgroup names.

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, please use GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Report a vulnerability") on this repository, or contact the maintainers privately. Include:

- A description of the vulnerability and potential impact
- Minimal steps or a script to reproduce the issue
- Affected version(s)

We will acknowledge receipt promptly and coordinate a fix and disclosure timeline.
