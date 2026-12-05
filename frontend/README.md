# RepoGuard frontend

Run from this directory with Node.js 24 and npm. No environment variables are required for the browser preview.

```powershell
npm ci
npm run dev
```

Use the local URL printed by Vite. To check the application and build it for distribution:

```powershell
npm test
npm run build
```

Serve `dist/` as a static site or double-click `dist/RepoGuard.html` for a self-contained preview. Hash routing works without server rewrite rules. Browser storage for the standalone preview depends on browser settings.

## Try the workflow

1. Open the sample conversation, select its source citation, and inspect the highlighted lines.
2. Upload a ZIP and open a file. The browser worker extracts supported UTF-8 source files. Preview limits are 4 MiB compressed, 3 MiB total accepted source, 256 KiB per file, and 3,000 archive entries.
3. Start a conversation in that repository. Ask “What file types are included?” or search for a function name. Open **Inspect decision** to review the local operation and its evidence.
4. Use Settings to change theme, wrap long lines, remove a repository, or exit to the account screens.

## Structure and integration

| Files under src/ | Responsibility |
| --- | --- |
| main.tsx, Home.tsx | Routes, workspace navigation, search, repository and conversation management, settings |
| Auth.tsx | Sign-in, signup and recovery screens with browser form validation |
| Upload.tsx, archive.ts, archive.worker.ts | ZIP selection, validation and off-thread extraction |
| Repository.tsx, Chat.tsx, ui.tsx | File browsing, questions, decision details, Markdown and line-linked citations |
| model.ts, preview.ts, sample/ | Frontend data types, local text matching, IndexedDB and sample files from the project’s indexer test fixture |
| style.css | Theme tokens, responsive layouts, code display and reusable controls |

The preview is a single browser workspace. Account forms never submit credentials. IndexedDB holds source files and chat history, sessionStorage tracks preview entry, and localStorage holds display preferences. The included walkthrough is a labeled example. New replies use local text matching and inventory counts. Verification, policy scores and model responses require backend data.

When implementing the API layer, replace local storage and search operations with authenticated repository upload/status, file content and summary, conversation CRUD, streamed replies, source ranges, agent actions and verification results. Cognito must supply the account and session flows. Upload limits, processing stages, ownership and cancellation should come from the actual service contracts.

Dependencies are pinned in package-lock.json. The frontend uses React, TypeScript, Vite, Tailwind, Lucide, React Router, Zod, Marked and fflate. Forms and dialogs use native browser controls. Server-state caching is deferred until the API layer exists.
