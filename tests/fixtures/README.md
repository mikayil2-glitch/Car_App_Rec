Labelled fixtures for edge cases the real inventory can't reproduce reliably.

- `missing_attributes.csv`: one complete listing, one listing whose drivetrain, gearbox
  and engine are "Unknown" with no engine size or interior color and a very long trim
  name, and one new truck. Used by tests/test_app.py through the `CAR_APP_DATA`
  environment variable; none of these cars are in a photo index.
