import os

import discord
from discord.ext import commands
from dotenv import load_dotenv
from openai import OpenAI
import asyncio
import recommender

from discord import app_commands

load_dotenv()
TOKEN = os.getenv("DISCORD_TOKEN")
OPEN_API_KEY = os.getenv("OPEN_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")

if OPEN_API_KEY:
    openai_client = OpenAI(api_key=OPEN_API_KEY)
    print("OpenAI API key is loaded and ready to go.")
else:
    openai_client= None
    print("OpenAI Key not found. Certain commands to malfunction.")

# Stores conversation history per user: {user_id: [ {role, content}, ... ]}
conversation_history = {}
MAX_HISTORY_MESSAGES = 20  # keep last 20 messages (10 exchanges) per user


intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix="!!",intents=intents)



@bot.event
async def on_ready():
    synced = await bot.tree.sync()
    print(f"Synced {len(synced)} commands")
    print(f"Logged in as {bot.user}")
    print("The movie bot is ready.")

def get_movie_request_from_openai(user_message):
    """
    Ask OpenAI to classify the user's movie question.

    It returns one of three results:

    1. A movie title only
       Example: Titanic

    2. GENERAL_RECOMMENDATION
       The user asks for a recommendation without naming a movie.

    3. NOT_MOVIE
       The question is unrelated to movies.
    """

    if openai_client is None:
        raise ValueError(
            "OPENAI_API_KEY is missing from the .env file."
        )

    instructions = """
    You are a movie title extractor.

    Return exactly one of these:

    1. If the user mentions a movie title, return ONLY the movie title.

    Examples:
    User: Titanic
    Output: Titanic

    User: Would I like Titanic?
    Output: Titanic

    User: Is The Matrix worth watching?
    Output: The Matrix

    User: Recommend me something funny.
    Output: GENERAL_RECOMMENDATION

    User: What should I watch tonight?
    Output: GENERAL_RECOMMENDATION

    User: What's 2 + 2?
    Output: NOT_MOVIE

    Return only the output.
    Do not explain.
    """

    response = openai_client.responses.create(
        model=OPENAI_MODEL,
        instructions=instructions,
        input=user_message,
    )

    return response.output_text.strip().strip('"')

@bot.hybrid_command(name="askmovie")
@app_commands.describe(
    user_id= "Your MovieLens user ID (e.g. 196)",
    question="Type your full movie question, e.g. 'Would I like Titanic?'"
)
async def askmovie(ctx, user_id: int, *, question: str = ""):
    """
    Enter a movie name to get a recommendation.

    Examples:.


        !!askmovie 196 Would I like Titanic?
        !!askmovie 196 What movie should I watch?
    """

    if question.strip() == "":
        await ctx.send(
            "Ask a movie question. Example: "
            "`!!askmovie 196 Would I like Titanic?`"
        )
        return

    if openai_client is None:
        await ctx.send(
            "The OpenAI API key is missing from the .env file."
        )
        return

    await ctx.send("Reading your movie question...")

    try:
        # The OpenAI SDK call is synchronous.
        # asyncio.to_thread keeps the Discord bot responsive.
        ai_result = await asyncio.to_thread(
            get_movie_request_from_openai,
            question,
        )
        print(f"User asked: {question}")
        print(f"OpenAI returned: {ai_result}")
    except Exception as error:
        await ctx.send(
            f"OpenAI request failed: {error}"
        )
        return

    result_type = ai_result.upper().strip()

    # A general question uses Surprise's top recommendation.
    if result_type == "GENERAL_RECOMMENDATION":
        try:
            recommendations = recommender.top_movies(
                user_id=user_id,
                count=1,
            )
        except ValueError as error:
            await ctx.send(str(error))
            return

        if len(recommendations) == 0:
            await ctx.send(
                "I could not create a recommendation."
            )
            return

        movie_id, title, score = recommendations[0]

        await ctx.send(
            f"My recommendation for MovieLens user {user_id} is "
            f"**{title}**.\n"
            f"Movie ID: {movie_id}\n"
            f"Predicted rating: {score:.2f}/5"
        )
        return

    # Stop when the question is unrelated to movies.
    if result_type == "NOT_MOVIE":
        await ctx.send(
            "I can only help with movies and movie recommendations."
        )
        return

    # OpenAI returned a title. Surprise makes the prediction.
    try:
        recommendation = recommender.recommend_by_title(
            user_id=user_id,
            partial_title=ai_result,
        )
    except ValueError as error:
        await ctx.send(
            f"OpenAI understood the title as `{ai_result}`, "
            f"but the recommender reported: {error}"
        )
        return

    movie_id, title, score, confidence = recommendation

    await ctx.send(
        f"OpenAI understood the movie as **{title}**.\n"
        f"Movie ID: {movie_id}\n"
        f"Predicted rating for MovieLens user {user_id}: "
        f"{score:.2f}/5\n"
        f"Title match: {confidence:.0f}%"
    )
import random

@bot.hybrid_command()
async def hello(ctx):
    """
    Just send (/hello) and you will get a response to your greeting!
    :param ctx:
    :return:
    """
    await ctx.send("Hello dude!")


PARROT_ART = r"""
              ██████████                                            
            ██░░░░░░░░░░████                                        
          ██░░░░░░░░░░░░░░░░██                                      
        ██░░░░░░░░░░░░░░░░░░░░██                                    
      ██░░░░░░██░░░░░░░░░░░░████                                    
    ██░░░░░░░░██░░████████░░██░░██                                  
    ██░░░░░░░░░░░░██░░░░░░██░░░░██                                  
  ████░░░░░░░░░░░░██░░░░░░██░░░░░░██                                
  ██░░░░░░░░░░░░░░██░░░░░░██░░░░░░░░██                              
██░░░░░░░░░░░░░░░░██░░░░████░░░░░░░░██                              
██░░░░░░░░░░░░░░░░░░██░░██░░░░░░░░░░██                              
██░░░░░░░░░░░░░░░░░░██░░██░░░░░░░░░░██                              
  ██░░░░░░░░░░░░░░░░░░██░░░░░░░░░░░░██                              
    ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██                            
    ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░████                        
    ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██                      
    ██░░██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██                    
    ██░░░░░░░░██░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██                  
    ████████████████████████████████████████████████                
"""
@bot.hybrid_command()
async def parrot(ctx):
    """
    Send /parrot and the bot will send you a parrot.
    :param ctx: /parrot or !!parrot
    :return:
    """
    await ctx.send(f"```\n{PARROT_ART}\n```")
@bot.hybrid_command(name="coin")
async def coin(ctx):
    """
    Flip a invisible coin with this command.
    :param ctx: Enter /coin or !!coin
    :return: Heads or Tails
    """
    result = random.choice(["Heads", "Tails"])
    await ctx.send(f"You got {result}!")

GIRAFFE = r"""
                     .c.
                   .d$$e$.
                .e$P"   ^*%
             .e$P"
           z$$$"
        z$$$$$F
     .d$$$$$$$F
  .d$$$$$$$$$$F
.3$$$$$$$$$$$$F
  $$$$$" ""$*$"
   P $"    $ $
  d d"     $ $
  $ *      $ $
   ) '     $ $
    % '    $ $
     % "   $ $
      - )  * * 
"""
@bot.hybrid_command()
async def giraffe(ctx):
    """
    Send /giraffe and the bot will send you a giraffe.
    :param ctx: /giraffe or !!giraffe
    :return:
    """
    await ctx.send(f"```\n{GIRAFFE}\n```")



@bot.hybrid_command(name ="movie")
@app_commands.describe(movie_id="Enter a Movie ID (1-1682) to identify the Movie Name")
async def movie(ctx, movie_id: int):


    """
    Enter a Movie ID to identify the Movie Name! [Movie ID is a # from 1-1682]
    :param ctx:
    :param movie_id:
    :return:
    """
    title = recommender.get_movie_title(movie_id)

    if title is None:
        await ctx.send("That movie ID was not found.")
        return


    await ctx.send(f"Movie {movie_id}: {title}")


@bot.hybrid_command(name ="search" )
@app_commands.describe(words ="Search a movie title.",)
async def search(ctx, *, words):
    """
    Search for a movie and the bot will return a movie name from the database or the closest match!
    """
    matches = recommender.search_movies(words)

    if len(matches) == 0:
        await ctx.send("No matching movies were found.")
        return

    lines = []

    for movie_id, title in matches:
        lines.append(f"{movie_id}: {title}")

    await ctx.send("\n".join(lines))



@bot.hybrid_command(name ="predict" )
@app_commands.describe(user_id ="A # from 1--943",
    movie_id="A number")
async def predict(ctx, user_id: int, movie_id: int):

    """
    Enter a Movie ID as well as a User ID to predict that user's rating for the movie!
    :param ctx:
    :param user_id:
    :param movie_id:
    :return:
    """
    title = recommender.get_movie_title(movie_id)

    if title is None:
        await ctx.send("That movie ID was not found.")
        return

    try:
        score = recommender.predict_rating(movie_id, user_id)
    except ValueError as error:
        await ctx.send(str(error))
        return

    await ctx.send(
        f"User {user_id} may rate {title} "
        f"about {score:.2f} out of 5."
    )



@bot.hybrid_command(name ="recommend" )
@app_commands.describe(user_id ="A # from 1--943",
    movie_name="Movie Title e.g. Titanic or Toy Story")
async def recommend(ctx, user_id: int, *, movie_name):
    """
    Enter a User ID as well as a Movie Title or close to it to get a recommendation for that user!
    """

    try:
        result = recommender.recommend_by_title(user_id, movie_name)
    except ValueError as error:
        await ctx.send(str(error))
        return

    movie_id, title, score, confidence = result

    await ctx.send(
        f"Closest title: {title}\n"
        f"Movie ID: {movie_id}\n"
        f"Predicted rating for user {user_id}: "
        f"{score:.2f}/5\n"
        f"Title match: {confidence:.0f}%"
    )



@bot.hybrid_command(name ="top" )
@app_commands.describe(user_id ="A # from 1--943",
                       count = "Number")
async def top(ctx, user_id: int, count: int = 5):
    """
    Enter a user id and optionally a count of movies you want recommended!
    """
    try:
        recommendations = recommender.top_movies(
            user_id=user_id,
            count=count,
        )
    except ValueError as error:
        await ctx.send(str(error))
        return

    lines = [
        f"Top recommendations for user {user_id}:"
    ]

    for movie_id, title, score in recommendations:
        lines.append(
            f"{movie_id}: {title} "
            f"({score:.2f}/5)"
        )

    await ctx.send("\n".join(lines))
@bot.hybrid_command(name="commands")
async def commands(ctx):
    """
    Enter this command to view all commands possible with TomatoBot!
    """
    message = (
        "**Tomato Bot Commands**\n"
        "`!!How_Are_You`\n"
        "`!!coin`\n"
        "`!!movie <movie_id>`\n"
        "`!!search <title words>`\n"
        "`!!predict <user_id> <movie_id>`\n"
        "`!!recommend <user_id> <movie title>`\n"
        "`!!name`\n"
        "`!!top <user_id> [count]`"
    )
    await ctx.send(message)

if TOKEN is None:
    print("ERROR: DISCORD_TOKEN was not found.")
else:
    bot.run(TOKEN)
