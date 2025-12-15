# Assistive Robotics A* Planner Sandbox (pygame)

A small interactive A* path-planning visualizer I use as an “occupancy-grid” sandbox: place a start/goal, draw obstacles, optionally add a soft safety buffer (“inflation” cost), then watch A* search + reconstruct the path.

**Inspiration / credit:** Inspired by Tech With Tim’s A* visualization work (Tim Ruscica): https://github.com/techwithtim  
I re-implemented the planner + UI from scratch and added robotics-oriented features (cost field / inflation, diagonal toggle, save/load).

---

## Install + Run

```bash
pip install pygame
python Astar_algorithm.py
