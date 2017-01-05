#Learning the common difference from Arithmetic progression with DeepLearning.scala


Deep learning could help us to know more about the patterns from certain data. Here is a very simple case to learn the the common difference from Arithmetic progression [AP](https://en.wikipedia.org/wiki/Arithmetic_progression ) with DeepLearning.scala, which might be the first deep learning framework in Scala. 

##Background


**Input**:
 Arithmetic progression as:
``` val input: INDArray = Array(Array(0, 1, 2), Array(3, 6, 9), Array(13, 15, 17)).toNDArray``` 


**Output**: 
 Common Difference of the certain AP as: 
```val expectedOutput: INDArray = Array(Array(1), Array(3), Array(2)).toNDArray```

So here we'd like to automatically learn the common difference from the AP, i.e. ```{1} from {0, 1, 2} ``` 
in which `2-1 = 1-0 = 1 `


##Network Design


### Step 1: Installing DeepLearning.scala

DeepLearning.scala is hosted on Maven Central repository.
If you use [sbt](http://www.scala-sbt.org), add the following settings in your `build.sbt`:

``` sbt
libraryDependencies += "com.thoughtworks.deeplearning" %% "differentiableany" % "latest.release"

libraryDependencies += "com.thoughtworks.deeplearning" %% "differentiablenothing" % "latest.release"

libraryDependencies += "com.thoughtworks.deeplearning" %% "differentiableseq" % "latest.release"

libraryDependencies += "com.thoughtworks.deeplearning" %% "differentiabledouble" % "latest.release"

libraryDependencies += "com.thoughtworks.deeplearning" %% "differentiablefloat" % "latest.release"

libraryDependencies += "com.thoughtworks.deeplearning" %% "differentiablehlist" % "latest.release"

libraryDependencies += "com.thoughtworks.deeplearning" %% "differentiablecoproduct" % "latest.release"

libraryDependencies += "com.thoughtworks.deeplearning" %% "differentiableindarray" % "latest.release"

addCompilerPlugin("com.thoughtworks.implicit-dependent-type" %% "implicit-dependent-type" % "latest.release")

addCompilerPlugin("org.scalamacros" % "paradise" % "2.1.0" cross CrossVersion.full)

fork := true
```

See [Scaladex](https://index.scala-lang.org/thoughtworksinc/deeplearning.scala) for settings for other build tools.

### Step 2: Design your neural network

DeepLearning.scala is a language for creating complex neural networks.
In the following sections, you will learn:
 * The type of a neural network
 * Using a neural network as a predictor
 * Creating a neural network
 * Training a neural network

#### 2.1 Define Input/Output Type 
Like a `scala.Function`, a neural network has its own input types and output types.

For example, the type of the neural network that accepts a N-dimensional array and returns another N-dimensional array is `(INDArray <=> INDArray)##T`.

``` scala
val myNeuralNetwork: (INDArray <=> INDArray)##T = ???
```

In `A <=> B`, A is the input type, and B is the output type. For the above example, both the input type and the output type are `INDArray`.

`##T` is a syntactic sugar to create implicit dependent types. See [implicit-dependent-type](https://github.com/ThoughtWorksInc/implicit-dependent-type) for more information about `##`.

In later sections of this article, you will replace `???` to a valid neural network.

#### 2.2 Using a neural network as a predictor

Like a normal `scala.Function`, you can pass the input data to the neural network, and it will return some results.
You can use the `predict` method to invoke a neural network.

``` scala
val input: INDArray = Array(Array(0, 1, 2), Array(3, 6, 9), Array(13, 15, 17)).toNDArray
val predictionResult: INDArray = myNeuralNetwork.predict(input)
```

#### 2.3 Creating a neural network

Like a normal Scala function definition, a neural network definition consists of a type definition for its parameter, a type definition for its return value, and a body that contains mathematical formulas, functions calls and control flows.

``` scala
def createMyNeuralNetwork(implicit input: From[INDArray]##T): To[INDArray]##T = {
  val initialValueOfWeight = Nd4j.randn(3, 1)
  val weight: To[INDArray]##T = initialValueOfWeight.toWeight
  input dot weight
}
```

### Step 3: Train your Neuro Network
#### 3.1  Weight Intialization 

A neural network is trainable.
It means that some variables in the neural network will be changed automatically according to some goals. Those variables are called `weight`.
You can create weight variables via the `toWeight` method, given its initial value.

In order to create a weight, you must create an `Optimizer`, which contains the rule how the weight changes. See [Scaladoc](https://javadoc.io/page/com.thoughtworks.deeplearning/unidoc_2.11/latest/com/thoughtworks/deeplearning/DifferentiableINDArray$$Optimizers$.html) for a list of built-in optimizers.

``` scala
implicit def optimizer: Optimizer = new LearningRate {
  def currentLearningRate() = 0.001
}
```

#### 3.2 `From` and `To` placeholders

When you create a neural network, you did not actually evaluate it.
Instead, you create only its structure.
Variables in the neural network are placeholders,
which will be replaced to actual values in the future training or prediction process.

`From` is the placeholder type for input parameter,
and `To` is the placeholder type for return values and other local variables.

`From` must be `implicit`, so that it will be automatically generated when you create the neural network. For example, you don't need to manually pass the `From` placeholder to `createMyNeuralNetwork`.

``` scala
val myNeuralNetwork: (INDArray <=> INDArray)##T = createMyNeuralNetwork
```

#### 3.3 Start training

You have learnt that weight will be changed automatically according to some goals.

In DeepLearning.scala, when training a neural network, the goal is always minimizing the absolute of the return value.

For example, if you repeatedly call `myNeuralNetwork.train(Array(Array(0, 1, 2), Array(3, 6, 9), Array(13, 15, 17)).toNDArray)`,
the neural network will try to minimize `input dot weight`.
Soon `weight` will become an array of zeros in order to make `input dot weight` zeros,
and `myNeuralNetwork.predict(Array(Array(0, 1, 2), Array(3, 6, 9), Array(13, 15, 17)).toNDArray)` will return `Array(Array(0), Array(0), Array(0)).toNDArray`.

What if you expect `myNeuralNetwork.predict(Array(Array(0, 1, 2), Array(3, 6, 9), Array(13, 15, 17)).toNDArray)` to return `Array(Array(1), Array(3), Array(2)).toNDArray`?

You can create another neural network that evaluates how far between `myNeuralNetwork`'s result and the expected result. The new neural network is usually called **loss function**.

``` scala
def lossFunction(implicit pair: From[INDArray :: INDArray :: HNil]##T): To[Double]##T = {
  val input = pair.head
  val expectedOutput = pair.tail.head
  abs(myNeuralNetwork.compose(input) - expectedOutput).sum
}
```

When the `lossFunction` get trained continuously, its return value will be close to zero, and the `myNeuralNetwork`'s result must be close to the expected result at the same time.

Note the `lossFunction` accept a [shapeless](https://github.com/milessabin/shapeless)'s `HList` as its parameter.
The `HList` consists of two N-dimensional arrays.
The first array is the input data used to train the neural network, and the second array is the expected output.


``` scala
val input: INDArray = Array(Array(0, 1, 2), Array(3, 6, 9), Array(13, 15, 17)).toNDArray
val expectedOutput: INDArray = Array(Array(1), Array(3), Array(2)).toNDArray

for (i <- 0 until 2000) {
  lossFunction.train(input :: expectedOutput :: HNil)
}

// The loss should close to zero
println(s"loss: ${ lossFunction.predict(input :: expectedOutput :: HNil) }")

// The prediction result should close to Array(Array(1), Array(0)).toNDArray
println(s"result: ${ myNeuralNetwork.predict(input) }")
```

## Summary

In this article, you have learnt:
* Creating neural networks dealing with complex data structures like `Double`, `INDArray` and `HList` like ordinary programming language
* Composing a neural networks into a larger neural network
* Training a neural network
* Using a neural network as a predictor

The complete source code used in this articles are:

``` scala
import com.thoughtworks.deeplearning.DifferentiableHList._
import com.thoughtworks.deeplearning.DifferentiableDouble._
import com.thoughtworks.deeplearning.DifferentiableINDArray._
import com.thoughtworks.deeplearning.DifferentiableAny._
import com.thoughtworks.deeplearning.DifferentiableINDArray.Optimizers._
import com.thoughtworks.deeplearning.Lift._
import com.thoughtworks.deeplearning.Poly.MathFunctions._
import com.thoughtworks.deeplearning.Poly.MathOps
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4s.Implicits._
import shapeless._

object GettingStarted extends App {

  implicit def optimizer: Optimizer = new LearningRate {
    def currentLearningRate() = 0.001
  }

  def createMyNeuralNetwork(implicit input: From[INDArray]##T): To[INDArray]##T = {
    val initialValueOfWeight = Nd4j.randn(3, 1)
    val weight: To[INDArray]##T = initialValueOfWeight.toWeight
    input dot weight
  }

  val myNeuralNetwork: (INDArray <=> INDArray)##T = createMyNeuralNetwork

  def lossFunction(implicit pair: From[INDArray :: INDArray :: HNil]##T): To[Double]##T = {
    val input = pair.head
    val expectedOutput = pair.tail.head
    abs(myNeuralNetwork.compose(input) - expectedOutput).sum
  }

  val input: INDArray = Array(Array(0, 1, 2), Array(3, 6, 9), Array(13, 15, 17)).toNDArray
  val expectedOutput: INDArray = Array(Array(1), Array(3), Array(2)).toNDArray

  for (i <- 0 until 2000) {
    lossFunction.train(input :: expectedOutput :: HNil)
  }

  // The loss should close to zero
  println(s"loss: ${ lossFunction.predict(input :: expectedOutput :: HNil) }")

  // The prediction result should close to Array(Array(1), Array(0)).toNDArray
  println(s"result: ${ myNeuralNetwork.predict(input) }")
}
```
