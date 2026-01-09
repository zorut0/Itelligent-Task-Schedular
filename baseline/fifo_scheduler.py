def fifo_schedule(tasks):
    time=0; done=0
    for t in tasks:
        time+=t["execution_time"]
        if time<=t["deadline"]: done+=1
    return done
