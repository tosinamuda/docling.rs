//! Live-database test for the MariaDB vector store (feature `mariadb`).
//!
//! Needs a real MariaDB 11.7+ (the `VECTOR` type ships in the server itself,
//! no extension to install). Point `RAG_MARIADB_TEST_URL` at a scratch
//! database — the test creates and drops its own tables, so an existing
//! schema in that database is left alone. Skips with a note when the env var
//! is absent, so plain CI runs stay green (mirrors `onnx_embed.rs`).

#![cfg(feature = "mariadb")]

use docling_rag::embed::{Embedder, HashEmbedder};
use docling_rag::model::{Chunk, Document};
use docling_rag::store::mariadb::MariaDbStore;
use docling_rag::store::VectorStore;

#[tokio::test]
async fn knn_search_via_native_vector_index() {
    let Ok(url) = std::env::var("RAG_MARIADB_TEST_URL") else {
        eprintln!("skipping: RAG_MARIADB_TEST_URL not set (needs a live MariaDB 11.7+)");
        return;
    };

    let store = MariaDbStore::connect(&url, 64).await.unwrap();
    store.migrate().await.unwrap();
    store.clear().await.unwrap();

    let embedder = HashEmbedder::new(64);
    let doc = Document::new("mem://t", "T", "h1");
    store.upsert_document(&doc).await.unwrap();

    let texts = [
        "vector database semantic search",
        "banana smoothie recipe",
        "tokio async runtime",
    ];
    let mut chunks = Vec::new();
    for (i, t) in texts.iter().enumerate() {
        let mut c = Chunk::new(&doc.id, i as i64, *t, 0);
        c.embedding = Some(embedder.embed_one(t).await.unwrap());
        chunks.push(c);
    }
    store.insert_chunks(&chunks).await.unwrap();
    assert_eq!(store.count_chunks().await.unwrap(), 3);

    let q = embedder
        .embed_one("semantic search in a vector database")
        .await
        .unwrap();
    let hits = store.vector_search(&q, 2).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert!(
        hits[0].chunk.text.contains("vector database"),
        "got: {}",
        hits[0].chunk.text
    );
    assert!(hits[0].score >= hits[1].score);

    // Dedup lookup, document listing, and neighborhood/delete/clear.
    assert_eq!(
        store.find_document_by_hash("h1").await.unwrap(),
        Some(doc.id.clone())
    );
    assert_eq!(store.list_documents().await.unwrap().len(), 1);
    let neighborhood = store.chunk_neighborhood(&doc.id, 1).await.unwrap();
    assert_eq!(neighborhood.len(), 3);

    store.delete_document(&doc.id).await.unwrap();
    assert_eq!(store.count_chunks().await.unwrap(), 0);
    assert_eq!(store.count_documents().await.unwrap(), 0);

    store.upsert_document(&doc).await.unwrap();
    store.insert_chunks(&chunks).await.unwrap();
    store.clear().await.unwrap();
    assert_eq!(store.count_chunks().await.unwrap(), 0);
    assert!(store.vector_search(&q, 2).await.unwrap().is_empty());
}

#[tokio::test]
async fn rejects_wrong_dimension() {
    let Ok(url) = std::env::var("RAG_MARIADB_TEST_URL") else {
        eprintln!("skipping: RAG_MARIADB_TEST_URL not set (needs a live MariaDB 11.7+)");
        return;
    };

    let store = MariaDbStore::connect(&url, 8).await.unwrap();
    store.migrate().await.unwrap();
    assert!(store.vector_search(&[0.0; 4], 1).await.is_err());
}
