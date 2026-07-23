from pathlib import Path

import pandas as pd
from rapidfuzz import process
from surprise import Dataset, Reader, SVD


# FILE LOCATIONS
RATINGS_FILE = Path("ml-100k/u.data")
MOVIES_FILE = Path("ml-100k/u.item")


# CHECK THE DATASET
if not RATINGS_FILE.exists() or not MOVIES_FILE.exists():
    raise FileNotFoundError(
        "The MovieLens files were not found.\n"
        "Place the ml-100k folder beside main.py."
    )


# LOAD RATINGS AND MOVIE TITLES
ratings = pd.read_csv(
    RATINGS_FILE,
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"],
)

movies = pd.read_csv(
    MOVIES_FILE,
    sep="|",
    usecols=[0, 1],
    names=["movie_id", "title"],
    encoding="ISO-8859-1",
)


# Dictionaries let us convert between movie IDs and titles.
movie_id_to_title = dict(
    zip(movies["movie_id"], movies["title"])
)

movie_title_to_id = dict(
    zip(movies["title"], movies["movie_id"])
)


# Keep valid IDs so we can check student input.
known_user_ids = set(ratings["user_id"])
known_movie_ids = set(ratings["movie_id"])


# TRAIN THE SURPRISE MODEL
reader = Reader(rating_scale=(1, 5))

data = Dataset.load_from_df(
    ratings[["user_id", "movie_id", "rating"]],
    reader,
)

trainset = data.build_full_trainset()

model = SVD(random_state=42)
model.fit(trainset)

print("MovieLens data loaded.")
print("Surprise SVD model trained.")


# FUNCTIONS USED BY THE DISCORD BOT
def get_movie_title(movie_id):
    """Convert a movie ID into a movie title."""
    return movie_id_to_title.get(int(movie_id))


def search_movies(search_text, limit=10):
    """Find titles containing the supplied words."""
    matches = movies[
        movies["title"].str.contains(
            search_text,
            case=False,
            na=False,
            regex=False,
        )
    ].head(limit)

    return list(
        zip(
            matches["movie_id"].astype(int),
            matches["title"],
        )
    )


def find_closest_movie(partial_title):
    """
    Find the closest movie title.

    Returns:
        movie_id, movie_title, confidence

    Returns None when no close title is found.
    """
    match = process.extractOne(
        partial_title,
        movie_title_to_id.keys(),
        score_cutoff=60,
    )

    if match is None:
        return None

    matched_title = match[0]
    confidence = match[1]
    movie_id = int(movie_title_to_id[matched_title])

    return movie_id, matched_title, confidence


def predict_rating(user_id, movie_id):
    """Predict how a MovieLens user may rate one movie."""
    user_id = int(user_id)
    movie_id = int(movie_id)

    if user_id not in known_user_ids:
        raise ValueError(
            "That user ID is not in the MovieLens dataset."
        )

    if movie_id not in known_movie_ids:
        raise ValueError(
            "That movie ID is not in the MovieLens dataset."
        )

    prediction = model.predict(
        uid=user_id,
        iid=movie_id,
    )

    return prediction.est


def recommend_by_title(user_id, partial_title):
    """
    Match a title and predict the user's rating.

    Returns:
        movie_id, movie_title, predicted_rating, confidence
    """
    match = find_closest_movie(partial_title)

    if match is None:
        raise ValueError(
            "I could not find a close movie title."
        )

    movie_id, movie_title, confidence = match

    score = predict_rating(
        user_id=user_id,
        movie_id=movie_id,
    )

    return movie_id, movie_title, score, confidence


def top_movies(user_id, count=5):
    """
    Return the highest predicted movies that the user
    has not already rated.
    """
    user_id = int(user_id)
    count = max(1, min(int(count), 10))

    if user_id not in known_user_ids:
        raise ValueError(
            "That user ID is not in the MovieLens dataset."
        )

    rated_movie_ids = set(
        ratings.loc[
            ratings["user_id"] == user_id,
            "movie_id",
        ]
    )

    results = []

    for movie_id in known_movie_ids:
        if movie_id in rated_movie_ids:
            continue

        title = get_movie_title(movie_id)

        if title is None:
            continue

        score = model.predict(
            uid=user_id,
            iid=int(movie_id),
        ).est

        results.append(
            (int(movie_id), title, score)
        )

    results.sort(
        key=lambda movie: movie[2],
        reverse=True,
    )

    return results[:count]
