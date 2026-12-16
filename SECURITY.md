# Security policy

## Supported versions

whycite is in alpha. Security fixes go into the latest released version only.

| Version | Supported |
|---|---|
| latest 0.x release | yes |
| older releases | no |

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report them privately through GitHub: open the repository's **Security** tab and click
**Report a vulnerability**. Only the maintainer can see the report.

Please include what is affected, how to reproduce it, and what an attacker could do. whycite is
maintained by one person in their free time; I aim to reply within a week, and will tell you when a
fix is released and credit you if you wish.

## What to know when using whycite

These are not vulnerabilities, but they matter for how you use the library:

- **API keys** are read from environment variables (for example `OPENAI_API_KEY`). whycite sends
  them only in the request header and never writes them into cache keys, cache files, `repr` or
  error messages. Do not put keys into code.
- **Cache files are not encrypted.** `cache="file.sqlite"` stores every prompt and model answer,
  including your sources, in plain text. Treat the file like the data you attribute, and do not
  commit it.
- **Sources and answers are untrusted text.** The HTML report escapes everything it shows, so text
  such as `<script>` in a document is displayed, not run. Note that the sources are also sent to
  the LLM you configure, so a document can still try to influence the model's answers (prompt
  injection); attribution scores describe the model's behaviour, not whether a source is safe.
- **`base_url` decides where data goes.** whycite sends prompts only to the backend address you
  configure; check it before pointing whycite at a third-party server.
