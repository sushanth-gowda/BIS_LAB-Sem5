import random

NUM_PARTICLES = 10
MAX_ITER = 100

w = 0.5
c1 = 1
c2 = 1

def fitness(x):
    return -x*x + 5*x + 20


position = [random.uniform(0, 10) for _ in range(NUM_PARTICLES)]
velocity = [0 for _ in range(NUM_PARTICLES)]

pbest = position.copy()

gbest = max(pbest, key=fitness)


for t in range(MAX_ITER):

    for i in range(NUM_PARTICLES):

        if fitness(position[i]) > fitness(pbest[i]):
            pbest[i] = position[i]

    gbest = max(pbest, key=fitness)

    for i in range(NUM_PARTICLES):

        r1 = random.random()
        r2 = random.random()

        velocity[i] = (
            w * velocity[i]
            + c1 * r1 * (pbest[i] - position[i])
            + c2 * r2 * (gbest - position[i])
        )

        position[i] = position[i] + velocity[i]

print("Best Position:", gbest)
print("Best Fitness:", fitness(gbest))
