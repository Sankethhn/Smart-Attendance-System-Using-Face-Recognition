"""
Vector Store Module
High-performance embedding storage and search using FAISS
"""

import numpy as np
import json
import threading
from typing import List, Tuple, Optional, Dict
import os
import sys
import io
from contextlib import redirect_stdout, redirect_stderr

# Suppress FAISS verbose loading messages
with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
    import faiss


class FaissVectorStore:
    """
    FAISS-based vector store for face embeddings
    
    Uses Inner Product (IP) index with normalized vectors,
    equivalent to cosine similarity but faster.
    """
    
    def __init__(self, dimension: int = 512):
        """
        Initialize vector store
        
        Args:
            dimension: Embedding dimension (512 for Facenet512)
        """
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product for normalized vectors
        self.student_ids: List[int] = []  # Maps index position to student_id
        self.student_data: Dict[int, dict] = {}  # student_id -> {name, roll_number, embeddings}
        self._lock = threading.Lock()
        self._is_built = False
    
    def _normalize(self, embedding: np.ndarray) -> np.ndarray:
        """L2 normalize embedding for cosine similarity via dot product"""
        norm = np.linalg.norm(embedding)
        if norm > 0:
            return embedding / norm
        return embedding
    
    def build_index(self, students: List) -> int:
        """
        Build/rebuild index from student list
        
        Args:
            students: List of Student objects with embedding attribute
            
        Returns:
            Number of students indexed
        """
        with self._lock:
            # Reset index
            self.index = faiss.IndexFlatIP(self.dimension)
            self.student_ids = []
            self.student_data = {}
            
            embeddings = []
            
            for student in students:
                if not student.embedding:
                    continue
                    
                try:
                    # Parse embedding from JSON
                    if isinstance(student.embedding, str):
                        emb = np.array(json.loads(student.embedding), dtype=np.float32)
                    else:
                        emb = np.array(student.embedding, dtype=np.float32)
                    
                    # Normalize for cosine similarity
                    emb = self._normalize(emb)
                    
                    embeddings.append(emb)
                    self.student_ids.append(student.id)
                    self.student_data[student.id] = {
                        'name': student.full_name,
                        'roll_number': student.roll_number
                    }
                    
                except Exception:
                    continue
            
            if embeddings:
                embeddings_matrix = np.vstack(embeddings).astype(np.float32)
                self.index.add(embeddings_matrix)
                self._is_built = True
            
            return len(embeddings)
    
    def add_student(self, student_id: int, embedding: np.ndarray, 
                    name: str, roll_number: str):
        """
        Add single student to index (for real-time enrollment)
        
        Args:
            student_id: Student ID
            embedding: 512-D embedding (will be normalized)
            name: Student full name
            roll_number: Student roll number
        """
        with self._lock:
            emb = np.array(embedding, dtype=np.float32).reshape(1, -1)
            emb = self._normalize(emb.flatten()).reshape(1, -1)
            
            self.index.add(emb)
            self.student_ids.append(student_id)
            self.student_data[student_id] = {
                'name': name,
                'roll_number': roll_number
            }
    
    def search(self, query_embedding: np.ndarray, k: int = 5, 
               threshold: float = 0.50) -> List[Dict]:
        """
        Search for matching students
        
        Args:
            query_embedding: 512-D query embedding
            k: Number of nearest neighbors to return
            threshold: Maximum distance threshold (1 - similarity)
            
        Returns:
            List of matches: [{student_id, name, roll_number, distance, similarity}]
        """
        if not self._is_built or self.index.ntotal == 0:
            return []
        
        # Normalize query
        query = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
        query = self._normalize(query.flatten()).reshape(1, -1)
        
        # Search (returns similarities for IP index, higher = better)
        similarities, indices = self.index.search(query, min(k, self.index.ntotal))
        
        matches = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx < 0 or idx >= len(self.student_ids):
                continue
                
            # Convert similarity to distance (for compatibility with existing code)
            # similarity = 1 means identical, distance = 0
            distance = 1 - sim
            
            if distance > threshold:
                continue
                
            student_id = self.student_ids[idx]
            student_info = self.student_data.get(student_id, {})
            
            matches.append({
                'student_id': student_id,
                'name': student_info.get('name', 'Unknown'),
                'roll_number': student_info.get('roll_number', ''),
                'distance': float(distance),
                'similarity': float(sim)
            })
        
        return matches
    
    def search_batch(self, query_embeddings: List[np.ndarray], 
                     k: int = 3, threshold: float = 0.50) -> List[List[Dict]]:
        """
        Batch search for multiple faces
        
        Args:
            query_embeddings: List of 512-D embeddings
            k: Number of neighbors per query
            threshold: Maximum distance threshold
            
        Returns:
            List of match lists (one per query)
        """
        if not self._is_built or self.index.ntotal == 0:
            return [[] for _ in query_embeddings]
        
        # Normalize all queries
        queries = []
        for emb in query_embeddings:
            q = np.array(emb, dtype=np.float32)
            q = self._normalize(q)
            queries.append(q)
        
        queries_matrix = np.vstack(queries).astype(np.float32)
        
        # Batch search
        similarities, indices = self.index.search(
            queries_matrix, 
            min(k, self.index.ntotal)
        )
        
        all_matches = []
        for query_sims, query_indices in zip(similarities, indices):
            matches = []
            for sim, idx in zip(query_sims, query_indices):
                if idx < 0 or idx >= len(self.student_ids):
                    continue
                    
                distance = 1 - sim
                if distance > threshold:
                    continue
                    
                student_id = self.student_ids[idx]
                student_info = self.student_data.get(student_id, {})
                
                matches.append({
                    'student_id': student_id,
                    'name': student_info.get('name', 'Unknown'),
                    'roll_number': student_info.get('roll_number', ''),
                    'distance': float(distance),
                    'similarity': float(sim)
                })
            
            all_matches.append(matches)
        
        return all_matches
    
    @property
    def size(self) -> int:
        """Number of students in index"""
        return self.index.ntotal


# Global vector store instance
_vector_store: Optional[FaissVectorStore] = None
_store_lock = threading.Lock()


def get_vector_store() -> FaissVectorStore:
    """Get or create global vector store instance"""
    global _vector_store
    
    with _store_lock:
        if _vector_store is None:
            _vector_store = FaissVectorStore(dimension=512)
        return _vector_store


def rebuild_index(students: List) -> int:
    """Rebuild the global vector store index"""
    store = get_vector_store()
    return store.build_index(students)
