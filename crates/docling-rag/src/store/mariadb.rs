//! MariaDB vector store (feature `mariadb`).
//!
//! Uses MariaDB's native `VECTOR(N)` column type (server 11.7+, no extension or
//! plugin to install) plus a `VECTOR INDEX` for ANN search. Embeddings are bound
//! as raw little-endian `f32` bytes — the exact on-disk representation the
//! server expects, so no text round-trip through `VEC_FromText` is needed. This
//! mirrors the SQLite/sqlite-vec backend's byte-blob approach; MySQL's wire
//! protocol has no native vector type of its own, so the column is just a
//! same-sized `BLOB` from the driver's point of view.
//!
//! `VECTOR INDEX` requires `ENGINE=InnoDB` and a `NOT NULL` column; the index's
//! `DISTANCE` option is fixed to `cosine` at migrate time to match
//! [`vector_search`]'s query, which would otherwise silently fall back to a
//! full table scan (noted in MariaDB's own docs for `VEC_DISTANCE_COSINE`).
//!
//! Compile-checked here; exercised only against a live MariaDB with vector
//! support (11.7+).

use super::VectorStore;
use crate::math;
use crate::model::{Chunk, Document, Scored};
use crate::{RagError, Result};
use async_trait::async_trait;
use sqlx::mysql::{MySqlPool, MySqlPoolOptions};
use sqlx::Row;

/// MariaDB-backed store with native `VECTOR`/`VECTOR INDEX` KNN search.
pub struct MariaDbStore {
    pool: MySqlPool,
    dim: usize,
}

impl MariaDbStore {
    /// Connect to MariaDB at `url` (e.g. `mysql://user:pass@host:3306/dbname`),
    /// expecting `dim`-dimensional embeddings.
    pub async fn connect(url: &str, dim: usize) -> Result<Self> {
        let pool = MySqlPoolOptions::new()
            .max_connections(8)
            .connect(url)
            .await?;
        Ok(MariaDbStore { pool, dim })
    }
}

fn row_to_chunk(row: &sqlx::mysql::MySqlRow) -> Result<Chunk> {
    let metadata: String = row.try_get("metadata")?;
    Ok(Chunk {
        id: row.try_get("id")?,
        doc_id: row.try_get("doc_id")?,
        ordinal: row.try_get("ordinal")?,
        text: row.try_get("text")?,
        token_count: row.try_get("token_count")?,
        metadata: serde_json::from_str(&metadata).unwrap_or(serde_json::Value::Null),
        embedding: None,
    })
}

#[async_trait]
impl VectorStore for MariaDbStore {
    async fn migrate(&self) -> Result<()> {
        // sha256 hex is 64 chars, but the ingest pipeline briefly stores a
        // "pending:<hash>" sentinel (72 chars) before the real hash lands
        // (see docling-rag's Pipeline::ingest_one) — size for that, not just
        // the final value.
        sqlx::query(
            "CREATE TABLE IF NOT EXISTS documents (
                id VARCHAR(36) PRIMARY KEY,
                source_uri TEXT NOT NULL,
                title TEXT NOT NULL,
                hash VARCHAR(80) NOT NULL,
                metadata LONGTEXT NOT NULL,
                created_at VARCHAR(32) NOT NULL
            ) ENGINE=InnoDB",
        )
        .execute(&self.pool)
        .await?;
        sqlx::query("CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(hash)")
            .execute(&self.pool)
            .await?;
        // The vector column dimension and index distance metric are fixed at
        // migrate time. `metadata` is plain JSON-in-TEXT, same as the SQLite
        // backend — declared LONGTEXT rather than MariaDB's `JSON` alias
        // because the server reports `JSON` columns over the wire with the
        // binary-charset flag set, which sqlx decodes as SQL type `BLOB` and
        // refuses to hand back as a `String`.
        sqlx::query(&format!(
            "CREATE TABLE IF NOT EXISTS chunks (
                id VARCHAR(36) PRIMARY KEY,
                doc_id VARCHAR(36) NOT NULL,
                ordinal BIGINT NOT NULL,
                text LONGTEXT NOT NULL,
                token_count BIGINT NOT NULL,
                metadata LONGTEXT NOT NULL,
                embedding VECTOR({}) NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE,
                VECTOR INDEX (embedding) DISTANCE=cosine
            ) ENGINE=InnoDB",
            self.dim
        ))
        .execute(&self.pool)
        .await?;
        sqlx::query("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id)")
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn upsert_document(&self, doc: &Document) -> Result<()> {
        sqlx::query(
            "INSERT INTO documents (id, source_uri, title, hash, metadata, created_at)
             VALUES (?, ?, ?, ?, ?, ?)
             ON DUPLICATE KEY UPDATE
                source_uri = VALUES(source_uri),
                title = VALUES(title),
                hash = VALUES(hash),
                metadata = VALUES(metadata)",
        )
        .bind(&doc.id)
        .bind(&doc.source_uri)
        .bind(&doc.title)
        .bind(&doc.hash)
        .bind(serde_json::to_string(&doc.metadata)?)
        .bind(&doc.created_at)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn find_document_by_hash(&self, hash: &str) -> Result<Option<String>> {
        let row = sqlx::query("SELECT id FROM documents WHERE hash = ? LIMIT 1")
            .bind(hash)
            .fetch_optional(&self.pool)
            .await?;
        Ok(row.map(|r| r.get::<String, _>("id")))
    }

    async fn insert_chunks(&self, chunks: &[Chunk]) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        for c in chunks {
            let emb = c
                .embedding
                .as_ref()
                .ok_or_else(|| RagError::Store(format!("chunk {} has no embedding", c.id)))?;
            if emb.len() != self.dim {
                return Err(RagError::Store(format!(
                    "chunk {} embedding has dim {}, store expects {}",
                    c.id,
                    emb.len(),
                    self.dim
                )));
            }
            sqlx::query(
                "INSERT INTO chunks (id, doc_id, ordinal, text, token_count, metadata, embedding)
                 VALUES (?, ?, ?, ?, ?, ?, ?)",
            )
            .bind(&c.id)
            .bind(&c.doc_id)
            .bind(c.ordinal)
            .bind(&c.text)
            .bind(c.token_count)
            .bind(serde_json::to_string(&c.metadata)?)
            .bind(math::to_bytes(emb))
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    async fn vector_search(&self, query: &[f32], k: usize) -> Result<Vec<Scored>> {
        if query.len() != self.dim {
            return Err(RagError::Store(format!(
                "query embedding has dim {}, store expects {}",
                query.len(),
                self.dim
            )));
        }
        // `VEC_DISTANCE_COSINE` is cosine distance in [0, 2]; similarity = 1 -
        // distance. The `DISTANCE=cosine` vector index built in `migrate` makes
        // this an ANN lookup rather than a full table scan.
        let rows = sqlx::query(
            "SELECT id, doc_id, ordinal, text, token_count, metadata,
                    VEC_DISTANCE_COSINE(embedding, ?) AS distance
             FROM chunks
             ORDER BY distance
             LIMIT ?",
        )
        .bind(math::to_bytes(query))
        .bind(k as i64)
        .fetch_all(&self.pool)
        .await?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let distance: f64 = row.try_get("distance")?;
            out.push(Scored::new(row_to_chunk(row)?, 1.0 - distance as f32));
        }
        Ok(out)
    }

    async fn all_chunks(&self) -> Result<Vec<Chunk>> {
        let rows =
            sqlx::query("SELECT id, doc_id, ordinal, text, token_count, metadata FROM chunks")
                .fetch_all(&self.pool)
                .await?;
        rows.iter().map(row_to_chunk).collect()
    }

    async fn count_chunks(&self) -> Result<usize> {
        let row = sqlx::query("SELECT COUNT(*) AS n FROM chunks")
            .fetch_one(&self.pool)
            .await?;
        Ok(row.get::<i64, _>("n") as usize)
    }

    async fn count_chunks_for(&self, doc_id: &str) -> Result<usize> {
        let row = sqlx::query("SELECT COUNT(*) AS n FROM chunks WHERE doc_id = ?")
            .bind(doc_id)
            .fetch_one(&self.pool)
            .await?;
        Ok(row.get::<i64, _>("n") as usize)
    }

    async fn chunk_neighborhood(&self, doc_id: &str, ordinal: i64) -> Result<Vec<Chunk>> {
        let rows = sqlx::query(
            "SELECT id, doc_id, ordinal, text, token_count, metadata FROM chunks
             WHERE doc_id = ? AND ordinal BETWEEN ? - 1 AND ? + 1
             ORDER BY ordinal",
        )
        .bind(doc_id)
        .bind(ordinal)
        .bind(ordinal)
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(row_to_chunk).collect()
    }

    async fn count_documents(&self) -> Result<usize> {
        let row = sqlx::query("SELECT COUNT(*) AS n FROM documents")
            .fetch_one(&self.pool)
            .await?;
        Ok(row.get::<i64, _>("n") as usize)
    }

    async fn list_documents(&self) -> Result<Vec<Document>> {
        let rows =
            sqlx::query("SELECT id, source_uri, title, hash, metadata, created_at FROM documents")
                .fetch_all(&self.pool)
                .await?;
        rows.iter()
            .map(|row| {
                let metadata: String = row.try_get("metadata")?;
                Ok(Document {
                    id: row.try_get("id")?,
                    source_uri: row.try_get("source_uri")?,
                    title: row.try_get("title")?,
                    hash: row.try_get("hash")?,
                    metadata: serde_json::from_str(&metadata).unwrap_or(serde_json::Value::Null),
                    created_at: row.try_get("created_at")?,
                })
            })
            .collect()
    }

    async fn delete_document(&self, doc_id: &str) -> Result<()> {
        // chunks references documents ON DELETE CASCADE, but delete explicitly
        // so behavior matches even if the FK was created without the cascade.
        let mut tx = self.pool.begin().await?;
        sqlx::query("DELETE FROM chunks WHERE doc_id = ?")
            .bind(doc_id)
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM documents WHERE id = ?")
            .bind(doc_id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }

    async fn delete_documents_by_source(&self, source_uri: &str) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "DELETE FROM chunks WHERE doc_id IN (SELECT id FROM documents WHERE source_uri = ?)",
        )
        .bind(source_uri)
        .execute(&mut *tx)
        .await?;
        sqlx::query("DELETE FROM documents WHERE source_uri = ?")
            .bind(source_uri)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }

    async fn clear(&self) -> Result<()> {
        sqlx::query("DELETE FROM chunks")
            .execute(&self.pool)
            .await?;
        sqlx::query("DELETE FROM documents")
            .execute(&self.pool)
            .await?;
        Ok(())
    }
}

// Exercised in `tests/mariadb.rs`, gated behind `RAG_MARIADB_TEST_URL` since it
// needs a live MariaDB 11.7+ — the SQLite/Postgres backends' unit tests run
// in-process or not at all for the same reason (Postgres has none in-tree).
