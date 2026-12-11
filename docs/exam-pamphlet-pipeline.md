# Exam pamphlet pipeline

`POST /api/pamphlet` generates a Markdown study pamphlet for an ingested course.
Its summarization and composition calls use the application's configured
`note_generation` route, the same route used by study notes. Exam-bank planning
and question seeding use the existing exam-prep task routes.

## Data flow

1. PDF ingestion extracts page text and raster/vector figures. Figure assets are
   stored by document; each placement keeps its page, caption, surrounding text,
   and PDF-space bounding box.
2. Figure captions and coordinate anchors are added to their page text before
   chunking. Those page chunks are already part of the course FAISS/BM25 index.
   A `courses/<course>/sequences/<document-id>.json` sidecar records ordered
   chunk IDs and page-positioned figure events. Pamphlet generation backfills
   these sidecars for earlier ingests.
3. The generator walks every course chunk in file/page/part order. It maps all
   chunks into compact cited outlines, reduces large outline sets, then asks the
   configured model to compose a skimmable pamphlet with a comparison table and
   a Mermaid concept diagram.
4. The existing knowledge graph is included as a concept table and graph
   diagram. The existing exam-prep skill seeds up to six topics if the course's
   exam bank is empty; related bank questions and their answer key are appended.
5. The pamphlet is saved as
   `artifacts/courses/<course>/pamphlet/<topic-or-full_course>.md`. Extracted
   figures are served through the course figure API route.

The vector index remains text-embedding based. Figure captions, surrounding
text, page coordinates, and chunk page/part metadata provide text retrieval and
positional provenance; image-pixel embeddings and OCR for image-only content
are not part of this first implementation.
