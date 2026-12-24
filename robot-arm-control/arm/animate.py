"""Save a GIF of the arm doing pick-and-place under the neural-network controller."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from .robot import Model, task
from .controllers import NeuralNet
from .experiments import simulate

def main():
    model = Model()
    carry = task(model)[4]
    _, log = simulate(NeuralNet(), payload=0.5)
    frames = range(0, len(carry), 20)
    bodies = [model.m.body(n).id for n in
              ["shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3"]]
    fig = plt.figure(figsize=(5, 5)); ax = fig.add_subplot(projection="3d")
    arm, = ax.plot([], [], [], "o-", lw=4)
    part, = ax.plot([], [], [], "s", color="red", ms=9)
    trail, = ax.plot([], [], [], color="gray", lw=1)
    ax.set(xlim=(-.3, .8), ylim=(-.4, .7), zlim=(0, .9), xlabel="x (m)", ylabel="y (m)")
    path = []
    def draw(k):
        tip = model.tool(log["q"][k])
        pts = np.vstack([[0, 0, 0], model.d.xpos[bodies], tip])
        path.append(tip)
        arm.set_data_3d(*pts.T)
        part.set_data_3d(*(tip[:, None] if carry[k] else np.empty((3, 0))))
        trail.set_data_3d(*np.array(path).T)
        ax.set_title(f"t = {k*0.005:.1f} s")
    FuncAnimation(fig, draw, frames=frames).save("results/pick_and_place.gif", writer=PillowWriter(fps=10), dpi=80)

if __name__ == "__main__":
    main()
