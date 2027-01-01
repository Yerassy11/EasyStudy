import chromadb

from app.config import CHROMA_PATH, COLLECTION_NAME


def inspect_database():
    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Collection:", collection.name)
    print("Total chunks:", collection.count())

    results = collection.get(
        limit=3,
        include=[
            "documents",
            "metadatas",
            "embeddings"
        ]
    )

    for i in range(len(results["ids"])):

        print("\n---------------------")

        print("ID:", results["ids"][i])

        print("Text:", results["documents"][i][:300])

        print("Metadata:", results["metadatas"][i])

        print(
            "Vector dimensions:",
            len(results["embeddings"][i])
        )

        print(
            "First 5 values:",
            results["embeddings"][i][:5]
        )


if __name__ == "__main__":
    inspect_database()