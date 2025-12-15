"""
Assistive Robotics Path Planning Sandbox (A* on an occupancy grid)

What this is:
- A pygame A* visualizer I use as a quick "occupancy-grid planner" sandbox:
  start/goal + obstacles, optional diagonal moves, and optional "inflation cost"
  (soft safety buffer around obstacles).

Attribution / inspiration:
- Inspired by Tim Ruscica (Tech With Tim) A* visualization tutorial + repo:
  https://github.com/techwithtim/A-Path-Finding-Visualization
  (I re-implemented the planner + UI from scratch in a different structure.)

Note:
- Run as a normal python script (pygame window), not inside Jupyter.
"""

import json, math, heapq
import pygame

# ------------------ config ------------------
WIDTH = 820
ROWS  = 50
FPS   = 60

# states
EMPTY, WALL, START, GOAL, OPEN, CLOSED, PATH = range(7)

COLORS = {
  EMPTY:  (255,255,255),
  WALL:   (0,0,0),
  START:  (255,165,0),
  GOAL:   (64,224,208),
  OPEN:   (0,255,0),
  CLOSED: (255,0,0),
  PATH:   (128,0,128),
}

GRIDLINE = (165,165,165)
TEXTCOL  = (30,30,30)

# ------------------ helpers ------------------
def manhattan(a,b):
  return abs(a[0]-b[0])+abs(a[1]-b[1])

def euclidean(a,b):
  return math.hypot(a[0]-b[0], a[1]-b[1])

def inb(r,c,n): return 0<=r<n and 0<=c<n

def neighbors(rc, n, diag=False):
  r,c = rc
  dirs = [(1,0),(-1,0),(0,1),(0,-1)]
  if diag:
    dirs += [(1,1),(1,-1),(-1,1),(-1,-1)]
  for dr,dc in dirs:
    rr,cc = r+dr,c+dc
    if inb(rr,cc,n):
      yield (rr,cc), math.hypot(dr,dc)  # 1 for cardinal, sqrt(2) for diagonal

def reconstruct(came_from, cur, state, start, goal, draw):
  while cur in came_from:
    cur = came_from[cur]
    if cur!=start and cur!=goal:
      state[cur] = PATH
    draw()

def astar(draw, state, cost, start, goal, diag=False, heuristic="manhattan"):
  # clear old search colors
  for k,v in list(state.items()):
    if v in (OPEN,CLOSED,PATH):
      state[k] = EMPTY

  h = manhattan if heuristic=="manhattan" else euclidean

  g = {start:0.0}
  f = {start:h(start,goal)}
  came = {}

  pq = []
  push_id = 0
  heapq.heappush(pq,(f[start], push_id, start))
  open_set = {start}

  while pq:
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        return False

    _,_,cur = heapq.heappop(pq)
    if cur in open_set:
      open_set.remove(cur)

    if cur==goal:
      reconstruct(came, goal, state, start, goal, draw)
      return True

    if cur!=start and cur!=goal:
      state[cur] = CLOSED

    for nb, step_len in neighbors(cur, ROWS, diag):
      if state.get(nb,EMPTY)==WALL: 
        continue

      # robotics-ish: base step cost + optional "inflation" / soft cost field
      tentative = g[cur] + step_len + cost.get(nb,0.0)

      if tentative < g.get(nb, float("inf")):
        came[nb] = cur
        g[nb] = tentative
        f[nb] = tentative + h(nb,goal)

        if nb not in open_set:
          push_id += 1
          heapq.heappush(pq,(f[nb], push_id, nb))
          open_set.add(nb)
          if nb!=start and nb!=goal:
            state[nb] = OPEN

    draw()

  return False

def inflate_cost_field(state, cost, radius=4, strength=1.0):
  # soft cost bump around walls: quick-and-dirty "safety buffer"
  walls = [rc for rc,v in state.items() if v==WALL]
  if not walls: return
  for r in range(ROWS):
    for c in range(ROWS):
      rc = (r,c)
      if state.get(rc,EMPTY)==WALL: 
        cost[rc] = 0.0
        continue
      dmin = min(math.hypot(r-wr,c-wc) for (wr,wc) in walls)
      if dmin <= radius:
        # cost decays with distance
        cost[rc] = max(cost.get(rc,0.0), strength*(radius - dmin)/max(radius,1e-6))

def save_map(path, state, cost, start, goal):
  data = {
    "rows": ROWS,
    "start": list(start) if start else None,
    "goal": list(goal) if goal else None,
    "walls": [list(rc) for rc,v in state.items() if v==WALL],
    "cost": {f"{r},{c}": float(v) for (r,c),v in cost.items() if v>0}
  }
  with open(path,"w") as f: json.dump(data,f,indent=2)

def load_map(path):
  with open(path,"r") as f: data = json.load(f)
  st = {}
  co = {}
  s = tuple(data["start"]) if data["start"] else None
  g = tuple(data["goal"])  if data["goal"]  else None
  for rc in data.get("walls",[]):
    st[tuple(rc)] = WALL
  for k,v in data.get("cost",{}).items():
    r,c = map(int,k.split(","))
    co[(r,c)] = float(v)
  if s: st[s]=START
  if g: st[g]=GOAL
  return st,co,s,g

# ------------------ pygame UI ------------------
def main():
  pygame.init()
  win = pygame.display.set_mode((WIDTH,WIDTH))
  pygame.display.set_caption("Assistive Robotics A* Planner Sandbox")
  clock = pygame.time.Clock()
  font = pygame.font.SysFont("Menlo", 16)

  cell = WIDTH//ROWS

  state = {}  # (r,c)->STATE
  cost  = {}  # (r,c)->float
  start = None
  goal  = None

  diag = False
  heuristic = "manhattan"
  paint_mode = "wall"  # "wall" or "cost"
  cost_brush = 1.0

  def rc_from_mouse(pos):
    x,y = pos
    r = y//cell
    c = x//cell
    if inb(r,c,ROWS): return (r,c)
    return None

  def draw():
    win.fill((255,255,255))

    # cells
    for r in range(ROWS):
      for c in range(ROWS):
        rc = (r,c)
        v = state.get(rc, EMPTY)
        col = COLORS[v]

        # visualize soft costs as a faint gray overlay
        if v==EMPTY and cost.get(rc,0.0)>0:
          k = min(cost[rc], 1.0)
          shade = int(255 - 70*k)
          col = (shade,shade,shade)

        pygame.draw.rect(win, col, (c*cell, r*cell, cell, cell))

    # grid lines
    for i in range(ROWS+1):
      pygame.draw.line(win, GRIDLINE, (0,i*cell), (ROWS*cell,i*cell))
      pygame.draw.line(win, GRIDLINE, (i*cell,0), (i*cell,ROWS*cell))

    # HUD
    hud = f"mode:{paint_mode}  diag:{diag}  h:{heuristic}  cost_brush:{cost_brush:.2f}  (SPACE run) (C clear) (I inflate) (H toggle heuristic) (D diag)"
    txt = font.render(hud, True, TEXTCOL)
    win.blit(txt, (8, 8))
    pygame.display.update()

  run = True
  while run:
    clock.tick(FPS)
    draw()

    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        run = False

      # mouse: left paint, right erase
      if pygame.mouse.get_pressed()[0]:
        rc = rc_from_mouse(pygame.mouse.get_pos())
        if rc is None: continue

        if paint_mode=="wall":
          if start is None:
            start = rc
            state[rc] = START
          elif goal is None and rc!=start:
            goal = rc
            state[rc] = GOAL
          elif rc!=start and rc!=goal:
            state[rc] = WALL

        else:  # cost paint
          if rc!=start and rc!=goal and state.get(rc,EMPTY)!=WALL:
            cost[rc] = cost_brush

      if pygame.mouse.get_pressed()[2]:
        rc = rc_from_mouse(pygame.mouse.get_pos())
        if rc is None: continue
        if rc==start: start=None
        if rc==goal:  goal=None
        state.pop(rc, None)
        cost.pop(rc, None)

      if event.type == pygame.KEYDOWN:
        if event.key == pygame.K_SPACE and start and goal:
          # keep start/goal marked
          state[start] = START
          state[goal]  = GOAL
          ok = astar(draw, state, cost, start, goal, diag=diag, heuristic=heuristic)
          state[start] = START
          state[goal]  = GOAL
          pygame.display.set_caption(f"Assistive Robotics A* Planner Sandbox  | path_found={ok}")

        elif event.key == pygame.K_c:
          state.clear(); cost.clear()
          start=None; goal=None
          pygame.display.set_caption("Assistive Robotics A* Planner Sandbox")

        elif event.key == pygame.K_d:
          diag = not diag

        elif event.key == pygame.K_h:
          heuristic = "euclidean" if heuristic=="manhattan" else "manhattan"

        elif event.key == pygame.K_TAB:
          paint_mode = "cost" if paint_mode=="wall" else "wall"

        elif event.key == pygame.K_i:
          inflate_cost_field(state, cost, radius=4, strength=1.0)

        elif event.key == pygame.K_UP:
          cost_brush = min(cost_brush + 0.25, 5.0)

        elif event.key == pygame.K_DOWN:
          cost_brush = max(cost_brush - 0.25, 0.0)

        elif event.key == pygame.K_s:
          save_map("map.json", state, cost, start, goal)

        elif event.key == pygame.K_l:
          try:
            state, cost, start, goal = load_map("map.json")
          except Exception as e:
            print("load failed:", e)

  pygame.quit()

if __name__ == "__main__":
  main()
