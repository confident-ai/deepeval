# BenchEval docs

The pages behind [bencheval.com](https://bencheval.com). This folder holds the writing only; the site that renders it is built separately and picks up changes once they are merged to `main`.

```
docs/
├── content/     pages (MDX) and sidebar order (meta.json)
│   ├── docs/ guides/ tutorials/ integrations/
│   ├── changelog/
│   └── blog/    <yyyy_mmm>/<slug>/article.mdx
├── snippets/    MDX partials shared by several pages
└── media/       images, listed in each folder's _index.json
```

## Editing a page

- Find the page under `content/` and edit the MDX. The URL follows the file name: `content/docs/metrics-g-eval.mdx` is `/docs/metrics-g-eval`.
- A new page also needs an entry in the nearest `meta.json`, which sets its place in the sidebar.
- Pages under `content/docs` and `content/integrations` must declare `languages` in their frontmatter (`python`, `typescript`, or both).
- Link other pages with relative paths (`/docs/...`), not full URLs.

## Images

- Add the file to a folder under `media/` and list it in that folder's `_index.json` (file, title, alt, width, height, source).
- Use it with `<ImageDisplayer id="<folder>/<name>" />`. Remote image URLs are not allowed.

## Snippets

Content repeated across pages lives in `snippets/` and is pulled in with `<include cwd>snippets/<path>.mdx</include>`.

## Components

Pages can only use the components the site already provides (the ones you see in existing pages). A tag the site does not know fails its build, so copy usage from a nearby page instead of inventing one.
