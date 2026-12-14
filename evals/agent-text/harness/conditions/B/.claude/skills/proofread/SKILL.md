---
name: proofread
description: Proofread a blog post and leave the corrections as suggestions the local editor shows inline, to accept, edit or reject. Use when Luca asks to proofread, review or correct a post in content/blog.
---

# proofread a post

Write the corrections to `content/blog/<dir>/suggestions.json`, in the format `src/lib/suggestions.ts` defines. Never edit `index.md`: Luca accepts, edits or rejects each suggestion in `baggiponte/editor`. Skip notebook posts (`notebook:` in the frontmatter).

One suggestion per change, never a rewritten paragraph. Typos and grammar first, then clarity, then style: keep Luca's voice, suggest style only when it clearly reads better. Use `fact` for claims that look wrong or outdated, with the reason in `note`.

If `suggestions.json` already exists, add to it with new ids unless Luca asked for a fresh pass. Run `node scripts/check-suggestions.ts content/blog/<dir>` until it passes, then tell Luca how many suggestions you left, by kind.
