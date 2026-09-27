---
name: markdown-guide
description: Enforces workspace-specific markdown formatting standards and style conventions based on rule.md in this skill directory. Use when creating, modifying, or reviewing markdown documents in this repository.
---

# Markdown Guide Skill

This skill ensures that all generated and edited markdown files strictly adhere to the formatting conventions of this project.

---

## 1. Mandatory Rule Reference
- When authoring or revising markdown files, you **MUST** follow the specific syntax, style, and structural rules defined in the `rule.md` file located in the same directory as this skill (`.agents/skills/markdown-guide/rule.md`).
- Inspect `.agents/skills/markdown-guide/rule.md` before finalizing changes to verify adherence.

---

## 2. Execution Protocol
1. **Check Conventions**: Read `.agents/skills/markdown-guide/rule.md` to confirm the expected formatting for:
   - Heading hierarchy (`#`, `##`, `###`)
   - Code fence syntax and language identifiers
   - List formatting and indentations
   - Table layouts and spacing
2. **Apply Standards**: Format the document according to the guidelines specified in that file.
3. **Validate**: Ensure no extraneous formatting or non-compliant markdown structures are introduced.
