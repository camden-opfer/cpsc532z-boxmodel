# December 1 TODO
### Code TODOs
December 1
- ~~Logging so it can run on a server and still be useful~~
- ~~Function to read in timeseries and its parameters~~
- ~~Function to randomly choose timeseries, timestep pairs to train on~~

December 2
- ~~Write out big array to train on? At least record subsets used~~
- ~~Function to train NN from above timestep pairs. Save out NN params~~
- ~~Function to evaluate NN. Read in withheld timestep pairs using the record of what subset *was* used in training~~
- When running full codebase on Fir/Trillium, will need to run `hitranInit()` on login node to use internet for data retrieval. Also will want venv matching laptop one

### Open Questions
- If a simulation diverges quickly, is that important training data? If you exclude it, will the NN not diverge? If you include it, will NN quality degrade?
- How long do timesteps with and without absorption take? If too long, will parallelize the loop of $n$ parameter sets