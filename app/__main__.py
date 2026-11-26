"""python -m app   (set AQI_DEBUG=1 for Flask's debug mode; it is off by default)"""

import os

from app import create_app

if __name__ == "__main__":
    create_app().run(host=os.environ.get("AQI_HOST", "127.0.0.1"), port=int(os.environ.get("AQI_PORT", "5000")),
                     debug=os.environ.get("AQI_DEBUG") == "1")
