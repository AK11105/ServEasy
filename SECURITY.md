# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| latest (`main`) | ✅ |

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Please report security issues by emailing the maintainer directly or using [GitHub's private vulnerability reporting](https://github.com/AK11105/ServEasy/security/advisories/new).

Include:
- A description of the vulnerability
- Steps to reproduce
- Potential impact
- Any suggested fix (optional)

You can expect an acknowledgement within 48 hours and a resolution or mitigation plan within 14 days.

## Scope

Areas of particular concern for this project:

- API key authentication bypass
- Rate limiting circumvention
- Arbitrary code execution via model loading
- Path traversal in model artifact loading
- Secrets exposure via logs or API responses

## Known Ignored Advisories

| ID | Package | Reason | Reviewed |
|----|---------|--------|----------|
| PYSEC-2025-183 (CVE-2025-45768) | pyjwt | Disputed by pyjwt maintainers. No fix version exists. The issue is weak key length chosen by the caller, not the library. The application does not import pyjwt. | 2026-05-20 |
