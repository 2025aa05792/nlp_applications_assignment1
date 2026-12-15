"""
Part B: Ollama client.

Responsibilities:
1. Connect to the Ollama server.
2. Generate answers using an LLM.
3. Generate text embeddings using an embedding model.

This module will be reused by the RAG pipeline and evaluation code.
"""

import requests


class OllamaClient:
    """Reusable client for Ollama chat and embedding APIs."""

    def __init__(
        self,
        base_url="http://localhost:11434",
        chat_model="qwen2.5:7b-instruct",
        embedding_model="nomic-embed-text:latest",
        timeout=180,
    ):
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.timeout = timeout

    def chat(self, prompt, system_prompt=None, temperature=0):
        """
        Send a prompt to the Ollama chat model and return its response.
        """

        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        payload = {
            "model": self.chat_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        url = f"{self.base_url}/api/chat"

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
            return result["message"]["content"].strip()

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Could not communicate with Ollama: {error}"
            ) from error

        except (KeyError, ValueError) as error:
            raise RuntimeError(
                f"Unexpected Ollama chat response: {error}"
            ) from error

    def embed(self, texts, is_query=False):
        """
        Convert one or more text passages into embeddings.

        Nomic uses different prefixes for search queries and documents.
        """

        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return []

        if is_query:
            prefixed_texts = [
                "search_query: " + text for text in texts
            ]
        else:
            prefixed_texts = [
                "search_document: " + text for text in texts
            ]

        payload = {
            "model": self.embedding_model,
            "input": prefixed_texts,
        }

        url = f"{self.base_url}/api/embed"

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
            return result["embeddings"]

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Could not generate embeddings through Ollama: {error}"
            ) from error

        except (KeyError, ValueError) as error:
            raise RuntimeError(
                f"Unexpected Ollama embedding response: {error}"
            ) from error


if __name__ == "__main__":
    # Optional connection test. Run this only after Ollama is running
    # and both configured models have been downloaded.
    client = OllamaClient()

    print("Testing Ollama chat connection...")
    answer = client.chat(
        prompt="Reply with exactly: Ollama connection successful."
    )
    print("Chat response:", answer)

    print("\nTesting Ollama embedding connection...")
    vectors = client.embed(
        "This is a test passage for embedding generation."
    )
    print("Number of embeddings:", len(vectors))
    if vectors:
        print("Embedding dimensions:", len(vectors[0]))
