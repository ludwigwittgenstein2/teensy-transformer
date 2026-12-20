#pragma once
#include "model.h"
#ifdef __IMXRT1062__
#include <Arduino.h>
#define FLASH_DATA PROGMEM
#else
#define FLASH_DATA
#endif
#include "corpus.h"
namespace tiny {
constexpr int TrainSize = sizeof(training) - 1, ValSize = sizeof(validation) - 1,
              TestSize = sizeof(testing) - 1;
inline Real step(Model &net, Random &rng) {
    int offset = rng.next() % (TrainSize - 2 * N + 1);
    Real loss = net.loss(training + offset, true);
    net.p.update(Real(.002));
    return loss;
}
inline Real bpc(Model &net, const char *data, int length) {
    Real total = 0;
    int count = 0;
    for (int i = 0; i + 2 * N <= length; i += N) {
        total += net.loss(data + i);
        count++;
    }
    return total / (count * Real(.69314718056));
}
} // namespace tiny
