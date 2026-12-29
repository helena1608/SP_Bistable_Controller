## Project

Bistable controller project with open-loop nonlinear trajectory optimization using a IPOPT solver.
The controller starts from the loaded bistable, then the bistable jumps to a target height by converting the elastic energy into kinetic energy and snaps at landing, recapturing the kinetic energy of the fall in the elastic elements,

## Files
~~~
project/
├── README.md
├── requirements.txt
├── run_search.py               Searching for best initial parameters (d_init, alpha_init, dy_stop_init) to capture the most kinetic energy at landing
├── param_search.py             Fixed parameters fall 
├── heatmap_d_dystop.py         Heatmap to represent the limits of d and dy_stop
├── fall_part.py                Fall: screening, warm-start and optimization, snap into the loaded well at landing
├── jump_part.py                Jump: reach a target height with minimal motor work
├── full_cycle.py               Whole cycle: jump, fall and snap back to recapture the kinetic energy
├── multiple_jumps.py           Multiple jumps with the base of full_cycle.py with warm start method and recharging method
└── engine/              
    ├── config.py               Model data classes (nodes, springs)
    ├── physics.py              Actual dynamics (CasADi)
    ├── dynamics.py             Hopper with the (α, d, dy_stop) knobs baked in  
    ├── tasks.py                Initial tasks 
    ├── tasks.py                Tasks for fall, jump and full cycle  
    ├── rewards.py              Objectives examples           
    ├── mpc.py                  Trajectory optimizer                    
    └── landscape.py            (α, d) sweep behind the heatmap
└── Plots_and_Images/           Plots and images folder
└── logs/                       IPOPT logs folder (created when running)
└── results/                    Results of the optimization
~~~
