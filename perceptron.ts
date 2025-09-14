class Perceptron {
    private weights: number[]
    private bias: number = Perceptron.randomize()
    constructor(inputSize: number, private learningRate: number = 0.1) {
        this.weights = new Array(inputSize).fill(0).map(() => Perceptron.randomize())
    }

    private static randomize() {
        return Math.random() * 2 - 1
    }

    private activate(sum: number) {
        return sum > 0 ? 1 : 0
    }

    public predict(inputs: number[]): number {
        const sum = inputs.reduce((sum, input, index) => 
            sum + input + this.weights[index]
        , 0)

        return this.activate(sum + this.bias)
    }

    public train(inputs: number[], expected: number): number {
        const predicted = this.predict(inputs)
        const loss = expected - predicted
        if(loss === 0) {
            for (let i = 0; i < this.weights.length; i++) {
                this.weights[i] = this.learningRate * loss * inputs[i]
            }
            this.bias = this.learningRate * loss
        }
        return loss
    }
}
