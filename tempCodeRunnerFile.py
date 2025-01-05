from flask import Flask, render_template, request, jsonify
import pickle
import requests
import base64
import os
from urllib.parse import quote
import pandas as pd

app = Flask(__name__)

# Spotify API credentials
CLIENT_ID = "91fda8de2ab340d4b5162980243aeae1"
CLIENT_SECRET = "33c4e5ef08ce4b259093b647d7887476"

class SpotifyAPI:
    def __init__(self, client_id, client_secret):
        self.client_id = client_id
        self.client_secret = client_secret
        self.access_token = None
        self.get_access_token()
    
    def get_access_token(self):
        """Get Spotify access token"""
        auth_url = "https://accounts.spotify.com/api/token"
        
        auth_str = f"{self.client_id}:{self.client_secret}"
        auth_bytes = auth_str.encode("utf-8")
        auth_base64 = str(base64.b64encode(auth_bytes), "utf-8")
        
        headers = {
            "Authorization": f"Basic {auth_base64}",
            "Content-Type": "application/x-www-form-urlencoded"
        }
        
        data = {"grant_type": "client_credentials"}
        
        try:
            response = requests.post(auth_url, headers=headers, data=data)
            response.raise_for_status()
            self.access_token = response.json()["access_token"]
            print("Spotify access token obtained successfully!")
        except Exception as e:
            print(f"Error getting access token: {e}")
            self.access_token = None
    
    def search_track(self, track_name, artist_name):
        """Search for a specific track on Spotify"""
        if not self.access_token:
            return None
        
        query = f"track:{track_name} artist:{artist_name}"
        url = f"https://api.spotify.com/v1/search?q={quote(query)}&type=track&limit=1"
        
        headers = {
            "Authorization": f"Bearer {self.access_token}"
        }
        
        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            
            data = response.json()
            
            if data["tracks"]["items"]:
                track = data["tracks"]["items"][0]
                return {
                    "id": track["id"],
                    "name": track["name"],
                    "artist": track["artists"][0]["name"],
                    "album": track["album"]["name"],
                    "image": track["album"]["images"][0]["url"] if track["album"]["images"] else None,
                    "preview_url": track["preview_url"],
                    "external_url": track["external_urls"]["spotify"],
                    "duration": track["duration_ms"],
                    "uri": track["uri"]
                }
        except Exception as e:
            print(f"Error searching track {track_name} by {artist_name}: {e}")
        
        return None

class SpotifyRecommenderApp:
    """Load the trained recommendation model"""
    
    def __init__(self, model_path='spotify_recommender.pkl'):
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.df = model_data['df']
            self.feature_columns = model_data['feature_columns']
            print("Model loaded successfully!")
            
            # Load track names from CSV
            self.load_track_names()
            
            # Create search index
            self.create_search_index()
            
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            self.df = None
    
    def load_track_names(self):
        """Load track names from the CSV file"""
        try:
            csv_path = r'E:\ML Main Projects\Spotify Recommendation System\data\Clean_data\track_name.csv'
            self.track_names_df = pd.read_csv(csv_path)
            print(f"Loaded {len(self.track_names_df)} track names from CSV")
            
            # Assume CSV has columns for track name - adjust if needed
            # Common column names: 'track_name', 'name', 'TRACK_NAME', etc.
            if 'track_name' in self.track_names_df.columns:
                self.track_names_df['search_name'] = self.track_names_df['track_name'].str.lower()
            elif 'TRACK_NAME' in self.track_names_df.columns:
                self.track_names_df['search_name'] = self.track_names_df['TRACK_NAME'].str.lower()
            elif 'name' in self.track_names_df.columns:
                self.track_names_df['search_name'] = self.track_names_df['name'].str.lower()
            else:
                # If column name is different, use first column
                first_col = self.track_names_df.columns[0]
                self.track_names_df['search_name'] = self.track_names_df[first_col].str.lower()
                
        except Exception as e:
            print(f"Error loading track names CSV: {e}")
            self.track_names_df = None
    
    def create_search_index(self):
        """Create search indices for faster autocomplete"""
        if self.df is not None:
            self.df['search_term'] = (self.df['TRACK_NAME'].str.lower() + ' ' + 
                                     self.df['TRACK_ARTIST'].str.lower()).fillna('')
            
            self.unique_tracks = self.df[['TRACK_NAME', 'TRACK_ARTIST', 'SONG_CLEAN']].drop_duplicates()
            self.unique_tracks = self.unique_tracks.sort_values('TRACK_NAME')
    
    def search_songs_from_csv(self, query, limit=15):
        """Search only from the track_name.csv file"""
        if self.track_names_df is None or self.df is None:
            return []
        
        query_clean = query.lower().strip()
        results = []
        
        # Filter tracks from CSV that match the query
        matching_tracks = self.track_names_df[
            self.track_names_df['search_name'].str.contains(query_clean, na=False, case=False)
        ]
        
        # Match these with our main dataframe to get artist info
        for _, csv_row in matching_tracks.head(limit).iterrows():
            # Get the track name from CSV
            if 'track_name' in self.track_names_df.columns:
                track_name = csv_row['track_name']
            elif 'TRACK_NAME' in self.track_names_df.columns:
                track_name = csv_row['TRACK_NAME']
            elif 'name' in self.track_names_df.columns:
                track_name = csv_row['name']
            else:
                track_name = csv_row[self.track_names_df.columns[0]]
            
            # Find in main dataframe
            track_match = self.df[self.df['TRACK_NAME'].str.lower() == track_name.lower()]
            
            if not track_match.empty:
                row = track_match.iloc[0]
                results.append({
                    'name': row['TRACK_NAME'],
                    'artist': row['TRACK_ARTIST'],
                    'display': f"{row['TRACK_NAME']} - {row['TRACK_ARTIST']}"
                })
        
        return results
    
    def find_song(self, song_name):
        """Find song index by name"""
        if self.df is None:
            return None
            
        song_clean = song_name.lower().strip()
        
        matches = self.df[self.df['SONG_CLEAN'] == song_clean]
        
        if matches.empty:
            matches = self.df[self.df['SONG_CLEAN'].str.contains(song_clean, na=False)]
        
        if matches.empty:
            matches = self.df[self.df['TRACK_NAME'].str.lower() == song_clean]
        
        if not matches.empty:
            return matches.index[0]
        return None
    
    def get_recommendations(self, song_name, n_recommendations=6):
        """Get song recommendations"""
        if self.model is None or self.df is None:
            return None
            
        song_idx = self.find_song(song_name)
        
        if song_idx is None:
            return None
        
        input_song = self.df.iloc[song_idx]
        song_features = input_song[self.feature_columns].values.reshape(1, -1)
        
        distances, indices = self.model.named_steps['knn'].kneighbors(
            self.model.named_steps['scaler'].transform(song_features),
            n_neighbors=n_recommendations + 1
        )
        
        recommended_indices = [self.df.index[i] for i in indices[0][1:]]
        recommendations = self.df.loc[recommended_indices]
        
        similarity_scores = 1 - distances[0][1:]
        recommendations = recommendations.copy()
        recommendations['similarity'] = similarity_scores
        
        return recommendations[['TRACK_NAME', 'TRACK_ARTIST', 'PLAYLIST_GENRE', 
                               'TRACK_POPULARITY', 'similarity']]

# Initialize services
spotify_api = SpotifyAPI(CLIENT_ID, CLIENT_SECRET)
recommender = SpotifyRecommenderApp('spotify_recommender.pkl')

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html', client_id=CLIENT_ID)

@app.route('/recommend', methods=['POST'])
def recommend():
    """Get recommendations and Spotify data"""
    try:
        data = request.get_json()
        song_name = data.get('song_name', '').strip()
        
        if not song_name:
            return jsonify({'error': 'Please enter a song name'}), 400
        
        recommendations = recommender.get_recommendations(song_name, 6)
        
        if recommendations is None:
            return jsonify({'error': f'Song "{song_name}" not found in our database'}), 404
        
        results = []
        for _, rec in recommendations.iterrows():
            spotify_data = spotify_api.search_track(rec['TRACK_NAME'], rec['TRACK_ARTIST'])
            
            if spotify_data:
                results.append({
                    'name': spotify_data['name'],
                    'artist': spotify_data['artist'],
                    'album': spotify_data['album'],
                    'image': spotify_data['image'],
                    'preview_url': spotify_data['preview_url'],
                    'spotify_url': spotify_data['external_url'],
                    'duration': spotify_data['duration'],
                    'genre': rec['PLAYLIST_GENRE'],
                    'popularity': int(rec['TRACK_POPULARITY']),
                    'similarity': round(float(rec['similarity']), 3),
                    'uri': spotify_data['uri'],
                    'spotify_id': spotify_data['id']
                })
            else:
                results.append({
                    'name': rec['TRACK_NAME'],
                    'artist': rec['TRACK_ARTIST'],
                    'album': 'Unknown',
                    'image': None,
                    'preview_url': None,
                    'spotify_url': None,
                    'duration': 0,
                    'genre': rec['PLAYLIST_GENRE'],
                    'popularity': int(rec['TRACK_POPULARITY']),
                    'similarity': round(float(rec['similarity']), 3),
                    'uri': None,
                    'spotify_id': None
                })
        
        return jsonify({
            'input_song': song_name,
            'recommendations': results
        })
    
    except Exception as e:
        print(f"Error in recommend route: {e}")
        return jsonify({'error': f'An error occurred: {str(e)}'}), 500

@app.route('/search_songs')
def search_songs():
    """Search only from track_name.csv"""
    try:
        query = request.args.get('q', '').strip().lower()
        
        if len(query) < 2:
            return jsonify([])
        
        # Get suggestions only from CSV file
        suggestions = recommender.search_songs_from_csv(query, 20)
        
        # Format results
        formatted_suggestions = []
        for song in suggestions:
            formatted_suggestions.append({
                'name': song['name'],
                'artist': song['artist'],
                'display': song['display'],
                'source': 'local',
                'can_recommend': True
            })
        
        return jsonify(formatted_suggestions)
    
    except Exception as e:
        print(f"Error in search_songs: {e}")
        return jsonify([])

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)